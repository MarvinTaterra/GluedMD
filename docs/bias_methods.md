# Bias Methods

Register biases after you have added all CVs. Each call returns a 0-based bias index used for checkpoint and multi-walker operations.

**Recommended**: use named methods on `glued.Force`:

```python
import glued
force = glued.Force(pbc=True, temperature=300.0)
force.add_harmonic(cv_idx, kappa=100.0, at=0.0)
```

**Low-level**: use `addBias` directly (also works on `glued.Force`):

```python
import gluedplugin as gp
bias_idx = force.addBias(gp.GluedForce.BIAS_HARMONIC, [cv_idx], [100.0, 0.0], [])   # k, at
```

You can stack multiple biases on one force object. Their energies and gradients add up, so registration order does not change the result.

`addBias` validates the parameter layout and raises on a wrong length or an out-of-range value. A bias cannot act on a `CV_VOLUME` or `CV_CELL` value, or on an expression built from one: those CVs are read-only and Context creation fails (see [Collective Variables](collective_variables.md#restrictions)).

**Custom integrators.** GLUED updates biases with a history (MetaD, OPES, ABMD, EDS and similar) when the integrator calls `updateContextState`. OpenMM's built-in integrators do this. A `CustomIntegrator` must call `addUpdateContextState()` once per step; without it GLUED never deposits anything and raises no error.

### Periodic CVs

Dihedrals and puckering phases live on a circle of length 2π. GLUED recognises this from the CV type and measures every difference between such a CV and a reference value the short way around the circle. Harmonic and moving restraints, walls, ABMD, EDS, the extended Lagrangian and OPES do this with no flag.

- **MetaD, PBMetaD and external grids**: set `periodic=True` (or the periodicity flag) and grid bounds that span exactly 2π.
- **Walls**: act on half of the circle (see [below](#bias_upper_wall-8--bias_lower_wall-9)).
- **`BIAS_LINEAR` and `BIAS_MAXENT`**: linear in the CV itself. A linear function of an angle jumps where the angle crosses ±π, so bias `cos` and `sin` of the angle through an expression CV instead.
- **Expression and PyTorch CVs**: never treated as periodic, even when they return an angle. Only `BIAS_HARMONIC` provides a flag for this case.

---

## BIAS_HARMONIC (1)

Harmonic restraint: `V = Σ_d (k_d/2) * (s_d − s0_d)²`

| Argument | Value |
|---|---|
| `parameters` | `[k_0, at_0, k_1, at_1, ...]`: force constant and equilibrium position for each CV, interleaved |
| `integerParameters` | `[periodic]`: optional. `1` treats every CV of this bias as an angle and wraps `s_d − s0_d` by 2π before squaring. Dihedrals and puckering phases wrap in any case |

```python
# Restrain phi to -1.0 rad with k = 200 kJ/mol/rad²
force.add_harmonic(phi_idx, kappa=200.0, at=-1.0)

# Multi-CV: restrain both phi and psi simultaneously
force.add_harmonic([phi_idx, psi_idx], kappa=200.0, at=[-1.0, 1.2])

# An expression that is an angle has to be declared as one
half_sum = force.add_expression("(cv0 + cv1)/2", [phi_idx, psi_idx])
force.add_harmonic(half_sum, kappa=200.0, at=-1.0, periodic=True)

# Low-level form: k first, then the equilibrium position, then the periodic flag
force.addBias(gp.GluedForce.BIAS_HARMONIC, [phi_idx], [200.0, -1.0], [1])
```

Force constants must be non-negative. The periodic flag applies to every CV of the bias, so give an angular expression its own harmonic bias.

---

## BIAS_MOVING_RESTRAINT (2)

Harmonic restraint whose equilibrium position, force constant, or both change linearly between schedule points.

| Argument | Value |
|---|---|
| `parameters` | `[step_0, k_0_cv0, at_0_cv0, k_0_cv1, at_0_cv1, ..., step_1, k_1_cv0, at_1_cv0, ...]`: one row per schedule point, holding the step followed by a `(k, at)` pair for each CV (`1 + 2*D` values per row for `D` CVs) |
| `integerParameters` | `[numSchedulePoints]`: number of rows |

```python
# Sweep phi from -2.0 rad to 0 over 10000 steps
force.addBias(gp.GluedForce.BIAS_MOVING_RESTRAINT,
              [phi_idx],
              [0.0,    100.0, -2.0,   # step=0:     k=100, at=-2.0
               10000.0, 100.0,  0.0],  # step=10000: k=100, at=0
              [2])                      # 2 schedule points

# The same schedule with the named method: a list of (step, kappa, at)
force.add_moving_restraint(phi_idx, [(0, 100.0, -2.0), (10000, 100.0, 0.0)])
```

Steps must be non-negative and strictly increasing, and force constants non-negative. Before the first schedule point the bias uses the first row; after the last point it uses the last row. The target moves linearly from one scheduled value to the next while GLUED takes `s − at` for a dihedral around the circle, so a schedule from 3.0 to 3.5 rad crosses the ±π seam smoothly.

---

## BIAS_METAD (3)

Well-tempered Metadynamics. Deposits Gaussian hills on a fixed grid at regular intervals:

`V(s) = Σ_deposited  h_eff * exp[−Σ_d (s_d − c_d)²/(2σ_d²)]`

where `h_eff = height * exp[−V(s) / (kT*(γ−1))]` (well-tempering).

| Argument | Value |
|---|---|
| `parameters` | `[height, sigma_0, ..., sigma_D-1, gamma, kT, origin_0, ..., origin_D-1, max_0, ..., max_D-1]`: grouped sigmas and grid bounds (1 to 3 CVs) |
| `integerParameters` | `[pace, numBins_0, ..., numBins_D-1, isPeriodic_0, ..., isPeriodic_D-1]`: grouped bin counts followed by periodicity flags |

```python
force.add_metad(phi_idx, sigma=0.35, height=1.0, pace=500,
                grid_min=-3.14159, grid_max=3.14159,
                bins=360, periodic=True, gamma=15.0)
```

Set `gamma=None` for non-tempered MetaD (raw gamma=0); gamma=1 also disables tempering. Unlike `BIAS_PBMETAD`, which interleaves per-CV parameters, `BIAS_METAD` groups them. Outside non-periodic grid bounds, the bias clamps the energy to the edge value and sets its derivative to zero.

**Grid resolution.** The grid spacing `(max − origin) / numBins` must not exceed `sigma` in any dimension, or `addBias` raises an error. A Gaussian narrower than the spacing falls between grid points and produces wrong interpolated forces. For accurate forces, keep the spacing at or below `sigma/2`, the threshold above which PLUMED prints a warning. The `bins=100` default of `add_metad` is too coarse for a narrow `sigma` on a wide range, so set `bins` explicitly.

---

## BIAS_PBMETAD (4)

Parallel Bias Metadynamics (Pfaendtner & Bonomi 2015). Keeps one 1-D grid `V_i(s_i)` per CV and applies the combined bias:

`V = −kT * log[ (1/N) * Σ_i exp(−V_i(s_i)/kT) ]`

Every `pace` steps, each grid receives a Gaussian whose height is scaled by its weight `w_i = exp(−V_i/kT) / Σ_j exp(−V_j/kT)` and, for `gamma > 1`, by the well-tempering factor `exp[−V_i / (kT*(γ−1))]`. `gamma` 0 or 1 disables tempering.

| Argument | Value |
|---|---|
| `parameters` | `[height, gamma, kT, sigma_0, origin_0, max_0, sigma_1, origin_1, max_1, ...]`: global height, biasfactor, kT, then per-CV sigma, grid origin and grid max |
| `integerParameters` | `[pace, numBins_0, isPeriodic_0, numBins_1, isPeriodic_1, ...]` |

```python
kT = gp.GluedForce.kTFromTemperature(300.0)   # 2.494 kJ/mol
force.addBias(gp.GluedForce.BIAS_PBMETAD,
              [phi_idx, psi_idx],
              [1.0, 15.0, kT,            # height, gamma, kT
               0.35, -3.14159, 3.14159,  # phi: sigma, origin, max
               0.35, -3.14159, 3.14159], # psi: sigma, origin, max
              [500, 360, 1, 360, 1])      # pace, bins_phi, per_phi, bins_psi, per_psi
```

Outside the bounds of a non-periodic grid, that grid holds its edge energy and applies zero force, as in `BIAS_METAD`. The same grid-resolution rule applies: each grid's spacing must not exceed its `sigma`.

---

## BIAS_OPES (5)

On-the-fly Probability Enhanced Sampling (Invernizzi & Parrinello 2020). Builds a compressed non-parametric kernel density estimate of the CV probability distribution to construct a flat-histogram bias.

| Argument | Value |
|---|---|
| `parameters` | `[kT, gamma, sigma_0, ..., sigma_{D-1}, sigmaMin]`: thermal energy, biasfactor, one initial bandwidth per CV, and one minimum bandwidth shared by all CVs. Set every sigma to `0` for fully adaptive σ |
| `integerParameters` | `[variant, pace, maxKernels, adaptiveSigmaStride]`: `variant` (`0` = standard OPES_METAD, `1` = uniform target with fixed σ, `2` = OPES_METAD_EXPLORE), deposition interval `pace`, OPES kernel list capacity `maxKernels`, and `adaptiveSigmaStride` (read only with adaptive σ). All four are optional and default to `0`, `500`, `100000` and `10*pace` |

```python
force.add_opes(phi_idx, sigma=0.35, gamma=15.0, pace=500)
# temperature is inherited from Force(temperature=300.0);
# sigma_min defaults to 5% of the smallest sigma; max_kernels defaults to 100 000

# Low-level form of the same call
kT = gp.GluedForce.kTFromTemperature(300.0)
force.addBias(gp.GluedForce.BIAS_OPES, [phi_idx],
              [kT, 15.0, 0.35, 0.0175],   # kT, gamma, sigma, sigmaMin
              [0, 500, 100000])           # variant, pace, maxKernels
```

OPES accepts at most 16 CVs and requires `gamma > 1`. Sigmas must be all positive or all zero (adaptive), and `sigma_min` must not exceed a positive sigma. With adaptive σ, `add_opes` sets `sigma_min` to 1e-3 in units of the CV (PLUMED: 1e-6); pass a smaller value for a CV that fluctuates by less. In the `'metad'` and `'explore'` modes no kernel gets narrower than 1e-6. When the OPES kernel table is full and a new OPES kernel cannot merge into an existing one, the step raises an error; increase `max_kernels`. GLUED merges a new OPES kernel with its nearest neighbour at most once. It does not re-merge the result with another kernel, unlike PLUMED's default (`RECURSIVE_MERGE`). The density estimate is the same, while the table is slightly longer.

### Modes

Select one of three OPES variants with the `mode` keyword on `add_opes` (or the `variant` integer in `addBias`):

- **`mode='metad'`** (variant=0, default): standard OPES_METAD. Targets the well-tempered distribution `p^WT ∝ P(s)^(1/γ)` by reweighting the unbiased distribution `P(s)`. Uses adaptive Silverman σ and bias prefactor `(γ−1)/γ`. Reference: Invernizzi & Parrinello, *JPCL* **11**:2731 (2020).

- **`mode='explore'`** (variant=2): OPES_METAD_EXPLORE. Targets the same well-tempered distribution but estimates it directly from biased samples (plain KDE) instead of reweighting. Uses bias prefactor `(γ−1)`. Use this when CVs may be degenerate or the barrier is unknown. Reference: Invernizzi, Piaggi & Parrinello, *JCTC* **18**:3988 (2022).

  GLUED broadens your σ internally by √γ to target the wider well-tempered distribution. Pass the same σ you would use with METAD. PLUMED users matching `SIGMA=0.05 BIASFACTOR=10` pass `sigma=0.05` here too; GLUED applies the broadening automatically.

- **`mode='fixed_uniform'`** (variant=1): uniform target (γ→∞ equivalent) with fixed σ and bias prefactor 1. `gamma` sets only the barrier, `barrier = γ·kT`: the regularisation is `ε = exp(−barrier/kT)`, so the bias is bounded below by `−barrier`, as in PLUMED with `BIASFACTOR=inf`. Not compatible with adaptive σ. Specialised and rarely needed.

```python
# Standard OPES_METAD on alanine dipeptide
force.add_opes([phi, psi], sigma=0.05, gamma=10.0, pace=500, mode='metad')

# OPES_METAD_EXPLORE — same call, different mode
force.add_opes([phi, psi], sigma=0.05, gamma=10.0, pace=500, mode='explore')

# Fully-adaptive σ (PLUMED's SIGMA=ADAPTIVE) — Welford running variance
# updated every step; deposition is gated until adaptive_sigma_stride
# steps have elapsed. Defaults to 10×pace if omitted.
force.add_opes([phi, psi], sigma=None, gamma=10.0, pace=500,
               adaptive_sigma_stride=5000)   # 'adaptive' is also accepted
```

### When to use which σ mode

| σ flavour | When | API |
|---|---|---|
| **Fixed** | Every OPES kernel is deposited with the exact σ you pass. Only `mode='fixed_uniform'` does this | `sigma=0.5, mode='fixed_uniform'` |
| **Rescaled** | The σ you pass is the starting width; each deposit shrinks it by Silverman's rule as the number of (effective) samples grows. `'metad'` and `'explore'` do this with an explicit σ, e.g. σ ≈ 5 % of the CV range from a pilot run | `sigma=0.5` (any positive value) |
| **Fully adaptive** | First exploration of a new CV when the CV scale is unknown or you want PLUMED-like ADAPTIVE behaviour. You get this when `sigma` is omitted | `sigma=None` or `sigma='adaptive'` |

**Runtime diagnostics**:

```python
zed, rct, nker, neff = force.getOPESMetrics(context, bias_idx)
# bias_idx: the index add_opes / addBias returned for this OPES bias
# zed:  sum_uprob / (KDEnorm·nker)  — kernel-density normalisation
# rct:  kT · log(sum_weights / counter)  — c(t) reweighting indicator (kJ/mol)
# nker: number of compressed kernels
# neff: effective sample size
```

**Auto-stop**: `OPESConvergenceReporter` halts the simulation once the bias has become quiet, meaning `rct` changes little between checks or the effective sample size grows steadily. Both criteria look only at the history of the bias. A run that never left its first basin also looks quiet, so check that the CV went back and forth between the states of interest before relying on it:

```python
from OPESConvergenceReporter import OPESConvergenceReporter

reporter = OPESConvergenceReporter(force, tol=0.01, check_interval=50_000,
                                    post_convergence_steps=1_000_000)
reporter.run(simulation, max_steps=100_000_000)
print(f"Stop criterion met at step {reporter.converged_at_step}")
```

See [Python API: OPESConvergenceReporter](python_api.md#opesconvergencereporter) for details.

---

## BIAS_EXTERNAL (6)

Applies a precomputed bias from a regular grid in 1 to 3 CVs. The grid holds the bias energy itself; to flatten a known free-energy profile, pass its negative.

| Argument | Value |
|---|---|
| `parameters` | `[origin_0, ..., origin_{D-1}, max_0, ..., max_{D-1}, grid_val_0, ..., grid_val_{G-1}]`: grid extents followed by flattened grid values in kJ/mol |
| `integerParameters` | `[numBins_0, ..., numBins_{D-1}, isPeriodic_0, ..., isPeriodic_{D-1}]` |

Grid layout:
- `actualPoints_d = numBins_d + (isPeriodic_d ? 0 : 1)`
- Total points G = Π actualPoints_d
- Flat index: `sum_d(bin_d * stride_d)` where `stride_0 = 1`, `stride_d = stride_{d-1} * actualPoints_{d-1}`

Outside non-periodic grid bounds, the energy stays at the edge value and the force is zero, as in `BIAS_METAD`.

```python
# 1-D example: 5-bin periodic grid from 0 to 2π
import numpy as np
grid = np.sin(np.linspace(0, 2*np.pi, 5, endpoint=False))
force.addBias(gp.GluedForce.BIAS_EXTERNAL,
              [phi_idx],
              [0.0, 2*np.pi] + list(grid),
              [5, 1])   # 5 bins, periodic
```

---

## BIAS_ABMD (7)

Adiabatic Bias MD (Marchi & Ballone 1999), with the same definition as PLUMED's `ABMD`. For each CV, the bias tracks the squared distance from a target `TO`:

`ρ = (s − TO)²`

and `ρ_min`, the smallest `ρ` reached so far. The bias acts only when the CV moves back away from the target:

`V = κ/2 * (ρ − ρ_min)²` for `ρ > ρ_min`, and `V = 0` otherwise.

`ρ_min` starts at the first value of `ρ` and updates on the GPU each step. For a dihedral, GLUED measures `s − TO` the short way around the circle, so the bias follows the angle across ±π.

| Argument | Value |
|---|---|
| `parameters` | `[kappa_0, to_0, kappa_1, to_1, ...]`: per CV, force constant then target value `TO`. Because the bias is quadratic in `ρ`, `kappa` has units of kJ/mol per CV-unit⁴ |
| `integerParameters` | `[]` |

```python
force.add_abmd(phi_idx, kappa=200.0, to=-1.5)
```

---

## BIAS_UPPER_WALL (8) / BIAS_LOWER_WALL (9)

One-sided polynomial wall that activates beyond a threshold:

`V = κ * δ^n * exp(ε * δ)` for `δ > 0`, and `V = 0` otherwise,

where `δ = s − at` for UPPER_WALL and `δ = at − s` for LOWER_WALL.

| Argument | Value |
|---|---|
| `parameters` | `[at, kappa, epsilon, n]` per CV: threshold, force constant, exponential rate (1/CV unit), polynomial exponent. Requires `kappa >= 0` and `n >= 1` |
| `integerParameters` | `[]` |

```python
# Keep phi below 0.5 rad
force.add_upper_wall(phi_idx, at=0.5, kappa=100.0)          # n=2, eps=0.0 are defaults

# Keep phi above -0.5 rad
force.add_lower_wall(phi_idx, at=-0.5, kappa=100.0)

# Custom exponent and exponential rate (low-level)
force.addBias(gp.GluedForce.BIAS_UPPER_WALL,
              [phi_idx],
              [0.5, 100.0, 0.5, 4.0],   # at, kappa, eps, n
              [])
```

With the default `eps=0` this is the plain polynomial wall `κ * δ^n`. `eps` is not PLUMED's `EPS` length scale. To reproduce PLUMED's `κ * (δ/EPS)^n`, pass `kappa = κ / EPS**n` and leave `eps=0`.

**On a dihedral**, `δ` is the difference around the circle. An upper wall acts on the half circle from `at` to `at + π`, leaves the other half free, and jumps at `at + π`. The example above (an upper wall at 0.5 and a lower wall at −0.5) confines φ from both sides. A single wall does not close a circle: pushed hard enough, the angle leaves through the other side.

---

## BIAS_LINEAR (10)

Linear coupling: `V = Σ_d k_d * s_d`. Constant gradient, no grid.

| Argument | Value |
|---|---|
| `parameters` | `[k_0, k_1, ...]`: one coupling constant per CV |
| `integerParameters` | `[]` |

```python
force.add_linear(phi_idx, k=5.0)

# Multi-CV (low-level)
force.addBias(gp.GluedForce.BIAS_LINEAR, [phi_idx, psi_idx], [5.0, -2.0], [])
```

---

## BIAS_OPES_EXPANDED (11)

Fixed-weight expanded-ensemble bias. Each CV is one expansion variable `ΔU_l` in kJ/mol, so the number of target states equals the number of CVs. `ΔU_l/kT` must be the reduced-energy difference between target state `l` and the simulated state; for states that differ only in their Hamiltonian, this is `U_l − U_0`. You supply those CVs yourself (for example as expression CVs) along with one weight `w_l` per state. The bias is:

`V = −kT * [ log Σ_l w_l * exp(−ΔU_l/kT) − log Z ]`

Its derivative with respect to CV `l` is the normalised weight `p_l = w_l * exp(−ΔU_l/kT) / Σ_m w_m * exp(−ΔU_m/kT)`.

GLUED normalises the weights to sum to 1 and keeps them fixed. Unlike PLUMED's `OPES_EXPANDED`, this bias does not learn per-state free energies. It updates only `log Z`, the running average of the sum above, every `pace` steps. `log Z` shifts the bias energy by a constant and does not change the forces.

| Argument | Value |
|---|---|
| `parameters` | `[kT, w_0, w_1, ..., w_{D-1}]`: thermal energy of the simulation, then one positive weight per state (CV) |
| `integerParameters` | `[pace]`: steps between updates of `log Z`; optional, default 500 |

```python
# Two states defined by expression CVs dU0 and dU1 (kJ/mol), equal weights
kT = gp.GluedForce.kTFromTemperature(300.0)
force.addBias(gp.GluedForce.BIAS_OPES_EXPANDED, [dU0, dU1], [kT, 1.0, 1.0], [500])
```

For a temperature expansion that learns per-state free energies during the run, use OPES multithermal (`add_multithermal`, [BIAS_OPES_MULTITHERMAL](#bias_opes_multithermal-15)).

---

## BIAS_EXT_LAGRANGIAN (12)

Extended Lagrangian coupling. Adds a fictitious particle `s` for each CV, coupled by a spring: `V = Σ_d κ_d/2 * (cv_d − s_d)²`.

| Argument | Value |
|---|---|
| `parameters` | `[kappa_0, mass_0, kappa_1, mass_1, ...]`: per CV, coupling constant (kJ/mol/unit²) and fictitious mass (kJ/mol·ps²/unit²). Requires `kappa >= 0` and `mass > 0` |
| `integerParameters` | `[]` |

```python
force.addBias(gp.GluedForce.BIAS_EXT_LAGRANGIAN,
              [phi_idx],
              [5000.0, 50.0],   # kappa, mass
              [])
```

GLUED initialises `s` to the CV value with zero momentum on the first `updateState()` call. It then advances `s` once per step using the integrator's step size and the same leapfrog scheme that OpenMM applies to the atoms. Because `s` and the atoms are propagated with forces evaluated at the same time, total energy (including that of `s`) is conserved in an NVE run. The step size must resolve the oscillation of `s`, whose period is `2π·√(mass/κ)` (0.63 ps for the values above); 20 steps per period are enough.

The auxiliary variable is not thermostatted: it has no friction, no noise and no temperature parameter. Its energy comes only from its coupling to the CV. This bias is therefore not a temperature-accelerated scheme (AFED, TAMD or d-AFED), which requires holding `s` at a higher temperature. There is no accessor for `s`; it is stored only in the bias-state checkpoint. For a periodic CV, GLUED takes `cv − s` around the circle.

---

## BIAS_MAXENT (13)

Maximum Entropy restraint (Cesari et al. 2016). Adjusts a Lagrange multiplier λ so the ensemble average of the CV matches a target value under a Gaussian or Laplace error model. The bias is `V = kT * Σ_d λ_d * s_d`.

Every `pace` steps, the bias updates each multiplier as:

`λ += [κ / (1 + t/τ)] * (s + ξ − at)`

Here `t` counts the updates done so far (`step / pace`), so the learning rate starts at `κ` and decays on the time scale `τ` (in updates, not MD steps). `ξ` is the error-model correction: `−λσ²` for GAUSSIAN and `−λσ² / (1 − λ²σ²/(α+1))` for LAPLACE, and zero when `sigma = 0`. The LAPLACE term diverges at `|λ| = √(α+1)/σ`, so GLUED keeps `|λ|` below that value by 0.01 or by 1 %, whichever is less. For the inequality types, `ξ` uses the applied `λ`.

The bias is linear in the CV. For a dihedral, restrain `cos` and `sin` of the angle through expression CVs instead of the angle itself.

| Argument | Value |
|---|---|
| `parameters` | `[kT, sigma, alpha, at_0, kappa_0, tau_0, at_1, kappa_1, tau_1, ...]`: thermal energy, error magnitude σ, Laplace-prior parameter α (used only with errorType 1, but always required to be positive), then per-CV target value, initial learning rate κ and learning-rate decay time τ |
| `integerParameters` | `[pace, constraintType, errorType]`: `pace` is the update interval in steps; `constraintType` is 0 = EQUAL, 1 = GREATER (only λ ≤ 0 is applied), 2 = LESS (only λ ≥ 0 is applied); `errorType` is 0 = GAUSSIAN, 1 = LAPLACE (any other value is rejected). All three are optional and default to `1, 0, 0` |

```python
kT = gp.GluedForce.kTFromTemperature(300.0)
force.addBias(gp.GluedForce.BIAS_MAXENT,
              [phi_idx],
              [kT,      # kT
               0.0,     # sigma (error magnitude; 0 = no error model)
               1.0,     # alpha (Laplace prior; > 0, unused for GAUSSIAN)
               -1.0,    # target phi
               10.0,    # kappa (initial learning rate)
               1000.0], # tau (decay time, in updates)
              [500,     # pace
               0,       # EQUAL constraint
               0])      # GAUSSIAN error
```

---

## BIAS_EDS (14)

Experiment-Directed Simulation (White & Voth 2014). An adaptive linear restraint that steers the CV mean towards a target by updating the coupling λ with self-consistent gradient descent.

The bias accumulates the CV mean and variance over `pace` steps. At the end of each period, it takes one AdaGrad step on each CV's coupling and resets the statistics. For a dihedral, it computes the circular mean and measures the bias `λ·(s − target)` around the circle from the target; the bias jumps opposite the target, as any linear function of an angle must.

| Argument | Value |
|---|---|
| `parameters` | `[target_0, max_range_0, target_1, max_range_1, ..., kT]`: per-CV target mean and `max_range`, followed by thermal energy last |
| `integerParameters` | `[pace]`: averaging period in steps, at least 2; optional, default 500 |

`max_range` (kJ/mol per CV unit) caps a single coupling update: a CV's coupling changes by at most `max_range` per period. It does not bound the coupling itself, which can keep growing across periods. It must be positive; `add_eds` defaults to `25 kT`.

```python
force.add_eds(phi_idx, target=-1.0, max_range=5.0, pace=500)
# temperature is inherited from Force(temperature=300.0)

# Multi-CV (low-level)
kT = gp.GluedForce.kTFromTemperature(300.0)
force.addBias(gp.GluedForce.BIAS_EDS,
              [phi_idx, psi_idx],
              [-1.0, 5.0,   # phi: target, max_range
               1.2,  5.0,   # psi: target, max_range
               kT],         # kT, last
              [500])        # pace
```

---

## BIAS_OPES_MULTITHERMAL (15)

OPES multithermal expands one `CV_ENERGY` value over a ladder of inverse temperatures so a single replica at the reference temperature samples the whole range. Use `add_multithermal`, which adds the energy CV and builds the ladder for you.

| Argument | Value |
|---|---|
| `cvIndices` | `[energy_cv]`: one CV, which must be a `CV_ENERGY` |
| `parameters` | `[kT0, beta_0, beta_1, ..., beta_{N-1}]`: thermal energy at the reference (simulation) temperature in kJ/mol, then one inverse temperature `1/(R*T_l)` in mol/kJ per ladder entry. All values must be positive |
| `integerParameters` | `[pace, observationSteps, hasPressure]`: steps between updates of the per-temperature free-energy offsets (default 500); length of the unbiased observation window in units of `pace` (default 1 here, 100 in `add_multithermal`); 1 if a pressure in kJ/mol/nm³ follows the inverse temperatures in `parameters` (default 0) |

```python
force = glued.Force(temperature=300.0)            # the integrator must also run at 300 K
energy_cv, bias_idx = force.add_multithermal(300.0, 600.0, n_temps=16, pace=500)

# With a barostat: give its pressure (bar)
energy_cv, bias_idx = force.add_multithermal(300.0, 450.0, pace=500, pressure=1.0)
```

The bias is:

`V(U) = −kT0 * log[ (1/N) * Σ_l exp( −(β_l − β0) * U + ΔF_l / kT0 ) ]`

with `β0 = 1/kT0`. `ΔF_l` estimates the free-energy difference between ladder temperature `l` and the reference temperature. GLUED refines these estimates every `pace` steps with the OPES expanded-ensemble recursion.

**Observation window.** The bias applies nothing at first. During the window it records the energy every `pace` steps, then sets `ΔF_l = kT0 * (β_l − β0) * ⟨U⟩` from the mean, as in PLUMED's `OPES_EXPANDED`. The bias then depends only on `U − ⟨U⟩`, not on where the zero of energy lies. With the default of 100 observations and `pace=500`, the bias starts after about 50,000 steps.

An unrelaxed structure has a much higher energy than an equilibrated one, and offsets taken from it leave the bias ineffective for a long time. GLUED therefore extends the window until the energy stops drifting: the means of the last two quarters must agree within two standard deviations, and only those two quarters enter `⟨U⟩`. PLUMED has no such test; windows shorter than 8 observations are averaged without it. Equilibrating before the run remains the better start. A bias state restored with `setBiasState()` keeps its learned `ΔF_l` and is not initialised again.

**Constant pressure.** Under a barostat, temperature changes the distribution of the enthalpy `U + pV`, not of `U` alone. Given a pressure, the bias expands `U + pV` so every ladder temperature is an NPT ensemble at that pressure. At 1 bar the difference is negligible; at hundreds of bar it is not. Reweighting always needs the pressure and per-frame volume, whether or not the bias was built with a pressure:

```python
U, V, vol = [], [], []
for _ in range(n_frames):
    simulation.step(500)
    u, v = force.multithermal_uv(simulation.context)
    U.append(u); V.append(v)
    vol.append(simulation.context.getState().getPeriodicBoxVolume())   # OpenMM Quantity
weights, ess = glued.reweight_to_temperature(U, V, 300.0, 375.0, pressure=1000.0, volume=vol)
```

Starting all `ΔF_l` at zero instead makes the exponents of order `|U|/kT` (thousands for a solvated system). A single ladder temperature then carries all the weight and the run fails to sample multiple temperatures, leaving a very small effective sample size when reweighting.

`CV_ENERGY` requires the CUDA or OpenCL platform. See [Python API: glued.Force](python_api.md#bias-methods) for the remaining arguments and reweighting helpers.

---

## Stacking multiple biases

You can register multiple biases on the same force object. GLUED sums their gradients in the shared `cvBiasGradients` array before the scatter kernel runs. The biases do not interact with one another.

```python
# MetaD on phi + harmonic restraint on psi
force.add_metad(phi_idx, sigma=0.35, height=1.0, pace=500,
                grid_min=-3.14159, grid_max=3.14159, bins=360, periodic=True, gamma=15.0)
force.add_harmonic(psi_idx, kappa=50.0, at=0.0)
```

## Bias state checkpoint / restore

You can checkpoint and restore all stateful biases without rebuilding the simulation. This covers MetaD and PBMetaD grids, OPES kernels and statistics, OPES-expanded log Z, ABMD ρ_min, extended-Lagrangian s and momentum, EDS λ and averages, MaxEnt λ, and multithermal ΔF and observation window:

```python
# Save
blob = force.getBiasState()   # returns Python bytes

# Restore into a force that is already bound to a Context
force.setBiasState(blob)
```

The blob holds a `GPUS` magic header, a version integer and a hash of the force configuration, so GLUED rejects mismatched blobs instead of applying them partially. GLUED writes version 3 and can still read version 2. Both calls require a Context because the bias state lives in the Context's kernels, not in the Force object. The one-argument forms work when the force is bound to exactly one Context. Pass the Context explicitly (`getBiasState(ctx)`, `setBiasState(blob, ctx)`) when several Contexts share a System, and create the Context first before restoring into a freshly built or deserialized System.

`Context.reinitialize()` rebuilds the kernels with an empty bias, even with `preserveState=True`. Use `glued.reinitialize(context)` to carry the bias over.
