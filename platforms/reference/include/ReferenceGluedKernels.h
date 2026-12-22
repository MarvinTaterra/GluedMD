#ifndef REFERENCE_GLUED_KERNELS_H_
#define REFERENCE_GLUED_KERNELS_H_

#include "GluedKernels.h"
#include "openmm/Platform.h"
#include "openmm/System.h"

namespace GluedPlugin {

/**
 * GLUED evaluates CVs and biases on GPU platforms only. This kernel exists because OpenMM's
 * energy minimizer creates a CPU or Reference Context when forces exceed the range of the
 * GPU's fixed-point buffers: it adds the bias forces that GluedForceImpl takes from the GPU
 * Context to those of the CPU or Reference Context.
 */
class ReferenceCalcGluedForceKernel : public CalcGluedForceKernel {
public:
    ReferenceCalcGluedForceKernel(std::string name,
                                       const OpenMM::Platform& platform)
        : CalcGluedForceKernel(name, platform) {}

    void initialize(const OpenMM::System& system,
                    const GluedForce& force) override {}

    bool evaluatesCVs() const override { return false; }

    void addForces(OpenMM::ContextImpl& context,
                   const std::vector<OpenMM::Vec3>& forces) override;

    double execute(OpenMM::ContextImpl& context,
                   bool includeForces, bool includeEnergy) override;

    bool updateState(OpenMM::ContextImpl& context, long long step) override;

    void getCurrentCVs(OpenMM::ContextImpl& context,
                       std::vector<double>& values) override;

    std::vector<double> downloadCVValues() override;

    std::vector<char> getBiasStateBytes() override;
    void setBiasStateBytes(const std::vector<char>& bytes) override;

    std::vector<double> getOPESMetrics(int biasIndex) override;
    long long getNumOPESDeposits(int biasIndex) override;
    std::vector<float>  getKernelSigmas(int biasIndex) override;
};

} // namespace GluedPlugin

#endif // REFERENCE_GLUED_KERNELS_H_
