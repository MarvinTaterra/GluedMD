#ifndef OPENMM_GLUEDFORCEIMPL_H_
#define OPENMM_GLUEDFORCEIMPL_H_

#include "GluedForce.h"
#include "GluedKernels.h"
#include "openmm/internal/ForceImpl.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/Kernel.h"
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include "internal/windowsExportGlued.h"

namespace GluedPlugin {

/**
 * Internal implementation of GluedForce.  Bridges the public Force API to
 * the platform kernel (CalcGluedForceKernel).
 *
 * Key design constraints:
 * - Inherits ForceImpl directly (NOT CustomCPPForceImpl) so that all computation
 *   stays on the GPU without a CPU↔GPU round-trip.
 * - The lastStepIndex_ guard in updateContextState() ensures bias history is
 *   committed exactly once per step even when execute() is called multiple times.
 */
class OPENMM_EXPORT_GLUED GluedForceImpl : public OpenMM::ForceImpl {
public:
    GluedForceImpl(const GluedForce& owner);
    ~GluedForceImpl() override;

    void initialize(OpenMM::ContextImpl& context) override;

    const OpenMM::Force& getOwner() const override { return owner_; }

    void updateContextState(OpenMM::ContextImpl& context,
                            bool& forcesInvalid) override;

    double calcForcesAndEnergy(OpenMM::ContextImpl& context,
                               bool includeForces, bool includeEnergy,
                               int groups) override;

    std::map<std::string, double> getDefaultParameters() override;

    std::vector<std::string> getKernelNames() override;

    // Forwarded to kernel for checkpoint/restore
    std::vector<char> getBiasStateBytes() const;
    void setBiasStateBytes(const std::vector<char>& bytes);

    // Forwarded to kernel for live CV query
    void getCurrentCVs(std::vector<double>& values);

    // Download CV values from the last force evaluation
    std::vector<double> downloadCVValues();

    // Total applied bias energy (kJ/mol) from the last force evaluation.
    double downloadLastBias();

    // Returns [zed, rct, nker, neff] for the biasIndex-th OPES bias.
    std::vector<double> getOPESMetrics(int biasIndex);

    // Kernels deposited by the biasIndex-th OPES bias, merged ones included.
    long long getNumOPESDeposits(int biasIndex);

    // Rebuild the inner Context of the energy CV from the System's current forces.
    void refreshEnergyCV();

    // Per-kernel σ for the biasIndex-th OPES bias (flat float vector
    // of length numKernels * numCVsBias, row-major: kernel index outer).
    std::vector<float> getKernelSigmas(int biasIndex);

private:
    // Create the inner Context of the energy CV (replacing an existing one).
    void buildInnerContext();
    void deleteInnerContext();
    bool hasEnergyCV() const;
    // Energy and forces for a Context on a platform without CV kernels, taken from the GPU
    // Context that this Force was last evaluated in.
    double mirrorLiveContext(OpenMM::ContextImpl& context, bool includeForces);

    const GluedForce& owner_;
    // The owner's impl registry, shared so the destructor can unregister even
    // if the owning Force was destroyed first (see GluedForce::impls_).
    std::shared_ptr<std::set<GluedForceImpl*>> registry_;
    OpenMM::Kernel kernel_;
    OpenMM::ContextImpl* context_ = nullptr;
    long long lastStepIndex_ = -1;
    bool evaluatesCVs_ = true;
    // When and on which thread this impl last evaluated the force (for mirrorLiveContext).
    unsigned long long evaluationSerial_ = 0;
    std::thread::id evaluationThread_;

    // CV_ENERGY (OPES multithermal): a linked inner Context holding a clone of the
    // System's forces EXCEPT GluedForces, used to evaluate the unbiased total PE
    // U and forces F. Owned here; created only if an energy CV is present.
    // (ATMForce/CustomCVForce pattern.)
    OpenMM::System* innerSystem_ = nullptr;
    OpenMM::Integrator* innerIntegrator_ = nullptr;
    OpenMM::Context* innerContext_ = nullptr;
};

} // namespace GluedPlugin

#endif // OPENMM_GLUEDFORCEIMPL_H_
