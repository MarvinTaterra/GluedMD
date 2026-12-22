#include "ReferenceGluedKernels.h"
#include "GluedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/reference/ReferencePlatform.h"

using namespace GluedPlugin;
using namespace OpenMM;
using namespace std;

static OpenMMException notAvailable() {
    return OpenMMException("GLUED: a Context on the CPU or Reference platform holds no CV values "
                           "or bias state; ask the CUDA or OpenCL Context");
}

void ReferenceCalcGluedForceKernel::addForces(ContextImpl& context, const vector<Vec3>& forces) {
    vector<Vec3>& total = *reinterpret_cast<ReferencePlatform::PlatformData*>(
        context.getPlatformData())->forces;
    for (size_t i = 0; i < forces.size(); i++)
        total[i] += forces[i];
}

// GluedForceImpl answers force evaluations of these Contexts itself (mirrorLiveContext).
double ReferenceCalcGluedForceKernel::execute(ContextImpl&, bool, bool) {
    throw notAvailable();
}

bool ReferenceCalcGluedForceKernel::updateState(ContextImpl&, long long) {
    return false;
}

void ReferenceCalcGluedForceKernel::getCurrentCVs(ContextImpl&, vector<double>&) {
    throw notAvailable();
}

vector<double> ReferenceCalcGluedForceKernel::downloadCVValues() {
    throw notAvailable();
}

vector<char> ReferenceCalcGluedForceKernel::getBiasStateBytes() {
    throw notAvailable();
}

void ReferenceCalcGluedForceKernel::setBiasStateBytes(const vector<char>&) {
    throw notAvailable();
}

vector<double> ReferenceCalcGluedForceKernel::getOPESMetrics(int) {
    throw notAvailable();
}

long long ReferenceCalcGluedForceKernel::getNumOPESDeposits(int) {
    throw notAvailable();
}

vector<float> ReferenceCalcGluedForceKernel::getKernelSigmas(int) {
    throw notAvailable();
}
