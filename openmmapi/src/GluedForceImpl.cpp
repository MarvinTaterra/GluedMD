#include "internal/GluedForceImpl.h"
#include "GluedKernels.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/OpenMMException.h"
#include "openmm/Context.h"
#include "openmm/System.h"
#include "openmm/Force.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/Vec3.h"
#include "openmm/serialization/XmlSerializer.h"
#include "openmm/State.h"
#include <atomic>
#include <cmath>
#include <map>
#include <string>
#include <vector>

using namespace GluedPlugin;
using namespace OpenMM;
using namespace std;

GluedForceImpl::GluedForceImpl(const GluedForce& owner)
    : owner_(owner) {}

GluedForceImpl::~GluedForceImpl() {
    // Unregister so the owning Force never dereferences a destroyed impl. This
    // goes through the shared registry, not through owner_: the Force may
    // already have been destroyed (see GluedForce::impls_).
    if (registry_)
        registry_->erase(this);
    deleteInnerContext();
}

void GluedForceImpl::initialize(ContextImpl& context) {
    context_ = &context;
    kernel_ = context.getPlatform().createKernel(
        CalcGluedForceKernel::Name(), context);
    CalcGluedForceKernel& kernel = kernel_.getAs<CalcGluedForceKernel>();
    kernel.initialize(context.getSystem(), owner_);
    evaluatesCVs_ = kernel.evaluatesCVs();
    if (!evaluatesCVs_ && (owner_.getNumCollectiveVariableSpecs() > 0 || owner_.getNumBiases() > 0)) {
        // This Context can only mirror a GPU Context (see mirrorLiveContext), and it is not
        // registered as one of the Contexts the Force is bound to.
        if (owner_.impls_->empty())
            throw OpenMMException("GLUED evaluates collective variables and biases on the CUDA "
                                  "and OpenCL platforms only; the " +
                                  context.getPlatform().getName() + " platform is not supported");
        return;
    }
    if (hasEnergyCV())
        buildInnerContext();

    // Register this impl so the Context-free checkpoint calls can delegate to it. Last, so
    // that a failed initialization leaves no entry behind.
    registry_ = owner_.impls_;
    registry_->insert(this);
}

bool GluedForceImpl::hasEnergyCV() const {
    for (int i = 0; i < owner_.getNumCollectiveVariableSpecs(); i++) {
        int type; std::vector<int> atoms; std::vector<double> params;
        owner_.getCollectiveVariableInfo(i, type, atoms, params);
        if (type == GluedForce::CV_ENERGY)
            return true;
    }
    return false;
}

void GluedForceImpl::deleteInnerContext() {
    // Context first: it references the integrator and the System.
    delete innerContext_;
    delete innerIntegrator_;
    delete innerSystem_;
    innerContext_ = nullptr;
    innerIntegrator_ = nullptr;
    innerSystem_ = nullptr;
}

// CV_ENERGY (OPES multithermal): build a linked inner Context holding all of the System's
// forces EXCEPT GluedForces. The inner context then yields the UNBIASED potential energy U
// (and forces F): every GLUED bias is absent by construction (ATMForce pattern).
void GluedForceImpl::buildInnerContext() {
    deleteInnerContext();
    const System& sys = context_->getSystem();
    innerSystem_ = new System();
    for (int i = 0; i < sys.getNumParticles(); i++)
        innerSystem_->addParticle(sys.getParticleMass(i));
    Vec3 a, b, c;
    sys.getDefaultPeriodicBoxVectors(a, b, c);
    innerSystem_->setDefaultPeriodicBoxVectors(a, b, c);
    // Clone every force except GluedForces. Constraints and virtual sites are
    // intentionally NOT copied (mirrors ATMForceImpl::copySystem / CustomCVForceImpl):
    //  - Constraints contribute no PE and no force to calcForcesAndEnergy (the
    //    integrator applies them), so U/F are unchanged by omitting them.
    //  - Virtual sites MUST be omitted for correctness, not as a limitation. The inner
    //    context's vsite positions are exact (copyState copies the outer posq, where the
    //    outer context already placed each vsite from its parents), so U is exact. The
    //    inner context, being vsite-free, leaves the raw force F_v on the vsite slot
    //    rather than folding it onto parents; the energy Jacobian carries that as the
    //    vsite atom's dU/dx entry; the chain-rule scatter deposits the bias force onto
    //    the OUTER vsite slot; and the OUTER context's distributeForcesFromVirtualSites
    //    (run in finishComputation, AFTER this scatter) redistributes it to the parent
    //    atoms exactly ONCE. Cloning the vsites here would make the inner pass fold F_v
    //    onto parents too, double-counting the M·F_v term. So OPC/TIP4P-D/TIP5P/
    //    a99SB-disp are supported out of the box (validated in tests/test_cv_energy_vsite.py).
    //    Caveat: assumes a standard integrator that recomputes vsite positions each step.
    for (int i = 0; i < sys.getNumForces(); i++) {
        const Force& f = sys.getForce(i);
        if (dynamic_cast<const GluedForce*>(&f) != nullptr)
            continue;
        innerSystem_->addForce(XmlSerializer::clone<Force>(f));
    }
    innerIntegrator_ = new VerletIntegrator(0.001);  // dummy; never stepped
    innerContext_ = context_->createLinkedContext(*innerSystem_, *innerIntegrator_);
    // Seed positions once so the inner context's hasSetPositions flag is set
    // (calcForcesAndEnergy throws otherwise). The device copyState kernel then
    // overwrites posq in place every step, bypassing setPositions. (CustomCVForce
    // pattern.) The kernel needs the inner ContextImpl* too — Context::getImpl()
    // is private to the kernel but accessible here via ForceImpl::getContextImpl.
    std::vector<Vec3> zeros(sys.getNumParticles(), Vec3());
    innerContext_->setPositions(zeros);
    kernel_.getAs<CalcGluedForceKernel>().setInnerContext(
        innerContext_, &getContextImpl(*innerContext_));
}

void GluedForceImpl::refreshEnergyCV() {
    if (!hasEnergyCV())
        throw OpenMMException("GluedForce::refreshEnergyCV: this Force has no energy CV");
    if (evaluatesCVs_)
        buildInnerContext();
    context_->systemChanged();
}

void GluedForceImpl::updateContextState(ContextImpl& context,
                                             bool& forcesInvalid) {
    // Guard: bias history must be committed exactly once per step, even when
    // execute() is called multiple times (minimization, constraint iteration).
    long long step = context.getStepCount();
    if (step == lastStepIndex_ || !evaluatesCVs_)
        return;
    lastStepIndex_ = step;
    if (kernel_.getAs<CalcGluedForceKernel>().updateState(context, step))
        forcesInvalid = true;
}

double GluedForceImpl::calcForcesAndEnergy(ContextImpl& context,
                                                bool includeForces,
                                                bool includeEnergy,
                                                int groups) {
    if ((groups & (1 << owner_.getForceGroup())) == 0)
        return 0.0;
    if (!evaluatesCVs_)
        return mirrorLiveContext(context, includeForces);
    static std::atomic<unsigned long long> serial{0};
    evaluationSerial_ = ++serial;
    evaluationThread_ = std::this_thread::get_id();
    return kernel_.getAs<CalcGluedForceKernel>().execute(
        context, includeForces, includeEnergy);
}

// OpenMM's LocalEnergyMinimizer repeats a force evaluation on the CPU (or Reference)
// platform when a force exceeds the range of the GPU's fixed-point buffers, which happens
// for any starting structure with a bad contact. It creates a second Context from the same
// System for this, and GLUED has no CV kernels for that platform. The biases are not the
// problem in such a structure, so their contribution is taken from the GPU Context, which
// the minimizer has just evaluated at the same coordinates.
double GluedForceImpl::mirrorLiveContext(ContextImpl& context, bool includeForces) {
    if (owner_.getNumCollectiveVariableSpecs() == 0)
        return 0.0;
    vector<Vec3> positions, livePositions;
    context.getPositions(positions);
    GluedForceImpl* live = nullptr;
    for (GluedForceImpl* impl : *owner_.impls_)
        if (impl->evaluationSerial_ > 0 && impl->evaluationThread_ == std::this_thread::get_id()
                && (live == nullptr || impl->evaluationSerial_ > live->evaluationSerial_))
            live = impl;
    bool samePositions = (live != nullptr);
    if (samePositions) {
        live->context_->getPositions(livePositions);
        samePositions = livePositions.size() == positions.size();
        for (size_t i = 0; samePositions && i < positions.size(); i++)
            for (int k = 0; k < 3; k++)
                if (fabs(positions[i][k] - livePositions[i][k]) > 1e-4 + 1e-6 * fabs(positions[i][k]))
                    samePositions = false;
    }
    if (!samePositions)
        throw OpenMMException("GLUED evaluates collective variables and biases on the CUDA and "
                              "OpenCL platforms only; a Context on the " +
                              context.getPlatform().getName() + " platform can only repeat the "
                              "last evaluation of a GPU Context of the same System");

    live->context_->calcForcesAndEnergy(true, true, 1 << owner_.getForceGroup());
    vector<Vec3> forces;
    vector<double> cvGradients;
    double energy = live->downloadLastBias();
    live->kernel_.getAs<CalcGluedForceKernel>().downloadBiasForces(forces, cvGradients);

    // The gradient of an energy CV is the force of the System itself, which is what the GPU
    // cannot represent here. Evaluate it on this platform, and correct the bias energy to
    // first order for the difference in U.
    if (hasEnergyCV()) {
        if (innerContext_ == nullptr)
            buildInnerContext();
        Vec3 a, b, c;
        context.getPeriodicBoxVectors(a, b, c);
        innerContext_->setPeriodicBoxVectors(a, b, c);
        innerContext_->setPositions(positions);
        for (const auto& parameter : innerContext_->getParameters())
            innerContext_->setParameter(parameter.first, context.getParameter(parameter.first));
        State state = innerContext_->getState(State::Forces | State::Energy);
        const vector<double> cvValues = live->downloadCVValues();
        for (int spec = 0, slot = 0; spec < owner_.getNumCollectiveVariableSpecs(); spec++) {
            int type; std::vector<int> atoms; std::vector<double> params;
            owner_.getCollectiveVariableInfo(spec, type, atoms, params);
            if (type == GluedForce::CV_ENERGY && cvGradients[slot] != 0) {
                energy += cvGradients[slot] * (state.getPotentialEnergy() - cvValues[slot]);
                for (size_t i = 0; i < forces.size(); i++)
                    forces[i] += state.getForces()[i] * cvGradients[slot];
            }
            slot += (type == GluedForce::CV_PATH) ? 2 : 1;
        }
    }
    if (includeForces)
        kernel_.getAs<CalcGluedForceKernel>().addForces(context, forces);
    return energy;
}

map<string, double> GluedForceImpl::getDefaultParameters() {
    return map<string, double>();
}

vector<string> GluedForceImpl::getKernelNames() {
    return {CalcGluedForceKernel::Name()};
}

vector<char> GluedForceImpl::getBiasStateBytes() const {
    return const_cast<GluedForceImpl*>(this)->kernel_
        .getAs<CalcGluedForceKernel>().getBiasStateBytes();
}

void GluedForceImpl::setBiasStateBytes(const vector<char>& bytes) {
    kernel_.getAs<CalcGluedForceKernel>().setBiasStateBytes(bytes);
    // The kernel's own step marker comes with the state and decides whether the current
    // step still has to be committed.
    lastStepIndex_ = -1;
    // The restored bias is a different potential: drop any cached forces.
    context_->systemChanged();
}

void GluedForceImpl::getCurrentCVs(vector<double>& values) {
    values = downloadCVValues();
}

vector<double> GluedForceImpl::downloadCVValues() {
    return kernel_.getAs<CalcGluedForceKernel>().downloadCVValues();
}

double GluedForceImpl::downloadLastBias() {
    return kernel_.getAs<CalcGluedForceKernel>().downloadLastBias();
}

vector<double> GluedForceImpl::getOPESMetrics(int biasIndex) {
    return kernel_.getAs<CalcGluedForceKernel>().getOPESMetrics(biasIndex);
}

long long GluedForceImpl::getNumOPESDeposits(int biasIndex) {
    return kernel_.getAs<CalcGluedForceKernel>().getNumOPESDeposits(biasIndex);
}

vector<float> GluedForceImpl::getKernelSigmas(int biasIndex) {
    return kernel_.getAs<CalcGluedForceKernel>().getKernelSigmas(biasIndex);
}
