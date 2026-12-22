#ifndef OPENMM_GLUEDFORCE_H_
#define OPENMM_GLUEDFORCE_H_

#include "openmm/Context.h"
#include "openmm/Force.h"
#include <memory>
#include <vector>
#include <set>
#include <string>
#include "internal/windowsExportGlued.h"

namespace GluedPlugin {

class GluedForceImpl;  // forward-declared so Force can track its live impls

/**
 * OpenMM Force for GPU-resident enhanced sampling.
 * Collective variable (CV) evaluation, bias evaluation and chain-rule force
 * scatter run in OpenMM's GPU kernels, so positions stay on the device.
 * The energy CV also passes one scalar per evaluation through the host.
 *
 * CVs and biases use integer type codes (CV_DISTANCE = 1, etc.) so
 * new kinds can be added incrementally without reshuffling the API.
 */
class OPENMM_EXPORT_GLUED GluedForce : public OpenMM::Force {
public:
    // CV type codes
    enum CVType {
        CV_DISTANCE           = 1,
        CV_ANGLE              = 2,
        CV_DIHEDRAL           = 3,
        CV_COM_DISTANCE       = 4,
        CV_GYRATION           = 5,
        CV_COORDINATION       = 6,
        CV_RMSD               = 7,
        CV_EXPRESSION         = 8,
        CV_PYTORCH            = 9,
        // Produces 2 output values per call: [s (progress), z (distance)].
        // addCollectiveVariable returns the index of s; z is at index+1.
        // params = [lambda, N_frames, frame0_x0, frame0_y0, frame0_z0, ...]
        CV_PATH               = 10,
        // Cartesian position: params[0] = component (0=x, 1=y, 2=z)
        CV_POSITION           = 11,
        // Distance RMSD: atoms = flat pair list, params = reference distances
        CV_DRMSD              = 12,
        // Contact map: atoms = pair list, params = per-pair [r0, n, m, w]
        CV_CONTACTMAP         = 13,
        // Plane normal: atoms[0..2] define the plane;
        // params[0] = component (0=x, 1=y, 2=z) of its unit normal
        CV_PLANE              = 14,
        // Projection on a fixed axis: atoms[0,1] = vector;
        // params = nonzero direction [nx, ny, nz]
        CV_PROJECTION         = 15,
        // Ring puckering: params[0] = ring size (5 or 6), params[1] = component.
        // 5-ring (torsion-based pseudorotation): 0=amplitude, 1=phase.
        // 6-ring (Cremer-Pople): 0=Q, 1=theta, 2=phi.
        CV_PUCKERING          = 16,
        // Dipole: params = [q_0..q_{N-1}, component] (0=x, 1=y, 2=z, 3=magnitude)
        CV_DIPOLE             = 17,
        // Box volume (nm^3); no atoms, no params
        CV_VOLUME             = 18,
        // Cell edge length: params[0] = component (0=a, 1=b, 2=c).
        // Cell angles are not implemented.
        CV_CELL               = 19,
        // Secondary structure (PLUMED ALPHARMSD/ANTIBETARMSD/PARABETARMSD,
        // TYPE=DRMSD): params = [subtype (0=alpha, 1=antibeta, 2=parabeta), r0 (nm)]
        // or [subtype, r0, n, m], where n and m are switch exponents (default 8, 12).
        // atoms = 5 backbone atoms per residue (N, CA, CB, C, O).
        CV_SECONDARY_STRUCTURE = 20,
        // PCA projection: atoms = selection (N atoms);
        // params = mean positions (3N values) then the PC vector (3N values)
        CV_PCA                = 21,
        // eRMSD for RNA: 3 atoms per residue (at most 64 residues);
        // params = [N_residues, cutoff, reference G-vectors (4 values per ordered residue pair)]
        CV_ERMSD              = 22,
        // Total unbiased potential energy U for OPES multithermal; no atoms, no params.
        // Evaluated in a linked inner context that omits every GluedForce; Jacobian dU/dx = -F.
        CV_ENERGY             = 23
    };

    // Bias type codes
    enum BiasType {
        BIAS_HARMONIC         = 1,
        BIAS_MOVING_RESTRAINT = 2,
        BIAS_METAD            = 3,
        BIAS_PBMETAD          = 4,
        BIAS_OPES             = 5,
        BIAS_EXTERNAL         = 6,
        BIAS_ABMD             = 7,
        // One-sided wall: V = kappa*d^n*exp(eps*d) for d > 0;
        // params = [at, kappa, eps, n] per CV
        BIAS_UPPER_WALL       = 8,
        BIAS_LOWER_WALL       = 9,
        // Linear coupling: V = sum_d k_d*cv_d; params = [k_0..k_{D-1}]
        BIAS_LINEAR           = 10,
        // Expanded-ensemble bias with fixed weights, one CV per state:
        // params = [kT, w_0..w_{D-1}], intParams = [pace]. Weights are not learned.
        BIAS_OPES_EXPANDED    = 11,
        // Extended Lagrangian coupling to an auxiliary variable per CV,
        // propagated by leapfrog steps without a thermostat:
        // params = [kappa, mass] per CV
        BIAS_EXT_LAGRANGIAN   = 12,
        // Maximum Entropy restraint: params = [kT, sigma, alpha,
        // (at, kappa, tau) per CV], intParams = [pace, type, errorType]
        BIAS_MAXENT           = 13,
        // EDS: params = [(target, max_range) per CV, kT], intParams = [pace]
        BIAS_EDS              = 14,
        // OPES multithermal: expands one CV_ENERGY over an inverse-temperature
        // ladder {β_l}. cvIndices = [energy CV value index]; params = [kT0, β_0..β_{N-1}]
        // or [kT0, β_0..β_{N-1}, p]; intParams = [pace, observationSteps=1, hasPressure=0].
        // Per-state ΔF_l are initialised from the observation-window mean energy
        // (ΔF_l = kT0·(β_l−β0)·<U>, with zero bias before that) and refined on the GPU
        // every pace steps. With pressure p (kJ/mol/nm^3), the bias expands the enthalpy
        // U + p·V so each state is an NPT ensemble at p.
        BIAS_OPES_MULTITHERMAL = 15
    };

    GluedForce();
    ~GluedForce() override;

    // Copies keep all CV, bias and configuration data, but drop Context bindings
    // (impls_). A copied Force is unbound until createImpl() runs for it.
    GluedForce(const GluedForce& other);
    GluedForce& operator=(const GluedForce& other);

    // --- CV management ---

    // Returns the first CV value index for this variable (s for PATH, the single
    // value for all other types). CV_PATH occupies 2 consecutive value slots.
    int addCollectiveVariable(int type, const std::vector<int>& atoms,
                              const std::vector<double>& parameters);
    // Total number of CV output values (PATH counts as 2, all others as 1).
    int getNumCollectiveVariables() const;
    // Number of addCollectiveVariable calls (always <= getNumCollectiveVariables()).
    int getNumCollectiveVariableSpecs() const;
    void getCollectiveVariableInfo(int idx, int& type, std::vector<int>& atoms,
                                   std::vector<double>& parameters) const;

    // --- Bias management ---

    int addBias(int type, const std::vector<int>& cvIndices,
                const std::vector<double>& parameters,
                const std::vector<int>& integerParameters);
    int getNumBiases() const;
    void getBiasInfo(int idx, int& type, std::vector<int>& cvIndices,
                     std::vector<double>& parameters,
                     std::vector<int>& integerParameters) const;

    // --- Global config ---

    // Informational, diagnostics and fallback only: stored and serialized, but
    // bias kernels do not read it for kT. Each temperature-dependent bias (such
    // as well-tempered MetaD or OPES) uses the kT passed in its parameter vector,
    // and changing this value does not alter biases already configured.
    void setTemperature(double kelvin);
    double getTemperature() const;

    // Convert a free-energy BARRIER (kJ/mol) to the OPES biasfactor gamma expected
    // by addBias(): gamma = BARRIER / kT (Invernizzi 2020), where
    // kT_kJ = 8.314462618e-3 * T_kelvin (R in kJ/mol/K).
    static double barrierToGamma(double barrier_kJ, double kT_kJ) {
        return barrier_kJ / kT_kJ;
    }
    static double kTFromTemperature(double temperatureKelvin) {
        return 8.314462618e-3 * temperatureKelvin;  // R * T in kJ/mol
    }

    bool usesPeriodicBoundaryConditions() const override { return usesPBC_; }
    void setUsesPeriodicBoundaryConditions(bool yes) { usesPBC_ = yes; }

    // --- Bias state checkpoint and restore ---
    // The Context-free overloads work when this Force is bound to one Context;
    // they throw when zero or several Contexts are live.

    std::vector<char> getBiasStateBytes() const;
    void setBiasStateBytes(const std::vector<char>& bytes);
    std::vector<char> getBiasStateBytes(OpenMM::Context& context) const;
    void setBiasStateBytes(OpenMM::Context& context, const std::vector<char>& bytes);

    // --- Live CV query ---

    void getCurrentCollectiveVariables(OpenMM::Context& context,
                                       std::vector<double>& values) const;

    /**
     * Returns diagnostics for one OPES bias. biasIndex is the global index
     * returned by addBias, counted over all biases of this force (not only OPES
     * biases); an index belonging to another bias type throws.
     *   [0] zed  = sum_uprob / (KDEnorm x nker): kernel-density normalisation
     *   [1] rct  = kT x log(sum_weights / counter): c(t) reweighting offset
     *              (levels off as the bias becomes quasi-static)
     *   [2] nker = numKernels: compressed OPES kernel count
     *   [3] neff = effective sample size, (1 + sum w)^2 / (1 + sum w^2)
     */
    std::vector<double> getOPESMetrics(OpenMM::Context& context, int biasIndex) const;

    /**
     * Number of OPES kernels deposited so far by one OPES bias, including those
     * merged into existing kernels (getOPESMetrics reports the count left after
     * merging). biasIndex is the global addBias index, as for getOPESMetrics.
     */
    long long getNumOPESDeposits(OpenMM::Context& context, int biasIndex) const;

    /**
     * Update the energy CV after parameters of another force change.
     *
     * CV_ENERGY runs in an internal copy of the System's forces created at
     * Context creation, which updateParametersInContext() does not update. Call
     * this method afterwards (with the new parameters stored on the System's
     * Force objects) to copy them again. Context parameters set with
     * setParameter() propagate automatically and need no call. Keeps the bias
     * state.
     */
    void refreshEnergyCV(OpenMM::Context& context) const;

    /**
     * Returns the per-kernel σ values stored by one OPES bias as a flat float
     * vector of length numKernels * numCVsBias in row-major order (kernel index
     * outer, CV index inner), or empty if no OPES kernels have been deposited.
     * biasIndex is the global addBias index, as for getOPESMetrics; a non-OPES
     * index throws.
     */
    std::vector<float> getKernelSigmas(OpenMM::Context& context, int biasIndex) const;

    // --- Test-only API ---
    void setTestForce(int mode, double scale);
    int getTestForceMode() const;
    double getTestForceScale() const;

    // Set bias gradients (dU/dCV_i) used by the scatter kernel for testing.
    // Must be called before Context creation; length must equal numCVs.
    void setTestBiasGradients(const std::vector<double>& gradients);
    std::vector<double> getTestBiasGradients() const;

    // --- Expression CVs ---
    // expression: algebraic string where cv0..cvN-1 map to inputCVIndices[0..N-1].
    // Returns the CV value index for this expression CV.
    int addExpressionCV(const std::string& expression, const std::vector<int>& inputCVIndices);
    void getExpressionCVInfo(int specIdx, std::string& expression, std::vector<int>& inputCVIndices) const;

    // --- PyTorch (TorchScript) CVs ---
    // torchScriptPath: path to a TorchScript model saved with model.save().
    // atomIndices: user-space atom indices whose positions are fed to the model.
    // parameters: optional scalars, stored and serialized with the CV but NOT
    // passed to the model; forward() receives the position tensor only.
    // Input: float32 tensor [N, 3] of positions in nm; output: scalar.
    // Returns the CV value index for this PyTorch CV.
    // Supported only on the CUDA platform compiled with libtorch.
    int addPyTorchCV(const std::string& torchScriptPath,
                     const std::vector<int>& atomIndices,
                     const std::vector<double>& parameters);
    std::string getPyTorchCVModelPath(int specIdx) const;

    // Download CV values from the last force evaluation (NaN before the first).
    std::vector<double> getLastCVValues(OpenMM::Context& context) const;

    // Total applied bias energy (kJ/mol, OPES plus walls/restraints) from the last
    // force evaluation, for OPES reweighting. Cached read-back; autograd-safe.
    double getLastBias(OpenMM::Context& context) const;

protected:
    OpenMM::ForceImpl* createImpl() const override;

private:
    friend class GluedForceImpl;   // allows impl to register itself
    struct CV {
        int type;
        std::vector<int> atoms;
        std::vector<double> params;
        std::string exprString;  // non-empty only for CV_EXPRESSION
    };
    struct Bias {
        int type;
        std::vector<int> cvIndices;
        std::vector<double> params;
        std::vector<int> intParams;
    };

    std::vector<CV> cvs_;
    int numCVValues_ = 0;   // total CV output values (PATH counts as 2)
    std::vector<Bias> biases_;
    double temperature_ = 300.0;
    bool usesPBC_ = false;
    int testForceMode_ = 0;
    double testForceScale_ = 0.0;
    std::vector<double> testBiasGradients_;
    // Live impls, one per Context created from a System containing this Force.
    // Non-owning: each impl registers itself in initialize() and unregisters in
    // its destructor. Not copied, so a copied Force is never bound to a Context.
    //
    // The set is shared with the impls (each holds the shared_ptr) so that an
    // impl can unregister without dereferencing this Force: the System, and with
    // it the Force, may already have been destroyed when a Context is torn down
    // (e.g. Python interpreter shutdown, or objects kept alive by a traceback,
    // where the destruction order is arbitrary).
    mutable std::shared_ptr<std::set<GluedForceImpl*>> impls_ =
        std::make_shared<std::set<GluedForceImpl*>>();
};

} // namespace GluedPlugin

#endif // OPENMM_GLUEDFORCE_H_
