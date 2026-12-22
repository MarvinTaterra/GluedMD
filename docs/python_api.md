# Python API Reference

## glued.Force  *(recommended)*

`glued.Force` is the recommended entry point. It inherits from `GluedForce` and adds:

- **Plain Python lists**: no `mm.vectori()` or `mm.vectord()` wrappers. NumPy arrays and numbers work too.
- **OpenMM Quantities**: accepted wherever a number is expected (`r0=3.5*unit.angstrom` converts to nm). Plain numbers use OpenMM units (nm, rad, kJ/mol, K, ps). A non-integral atom index, `pace` or number of bins raises.
- **Named CV methods**: `add_distance`, `add_dihedral`, `add_rmsd`, and others.
- **Named bias methods**: `add_opes`, `add_metad`, `add_harmonic`, and others.
- **Shared temperature**: set once on construction and reused by all temperature-dependent biases.

```python
import glued

force = glued.Force(pbc=True, temperature=300.0, group=1)
phi = force.add_dihedral([4, 6,  8, 14])
psi = force.add_dihedral([6, 8, 14, 16])
force.add_opes([phi, psi], sigma=0.05, gamma=10.0, pace=500)
system.addForce(force)
```

### Constructor

```python
glued.Force(pbc=False, temperature=None, group=None)   # all arguments are keyword-only
```

| Parameter | Description |
|---|---|
| `pbc` | Enable periodic boundary conditions (default `False`) |
| `temperature` | System temperature in K, used by OPES, multithermal, MetaD and EDS unless overridden per call |
| `group` | OpenMM force group (0 to 31); leave `None` for the default group |

### CV methods

| Method | CV type |
|---|---|
| `add_distance(atoms)` | `CV_DISTANCE` |
| `add_angle(atoms)` | `CV_ANGLE` |
| `add_dihedral(atoms)` | `CV_DIHEDRAL` |
| `add_com_distance(group_a, group_b)` | `CV_COM_DISTANCE` |
| `add_gyration(atoms)` | `CV_GYRATION` |
| `add_coordination(group_a, group_b, r0, n=6, m=12)` | `CV_COORDINATION` |
| `add_rmsd(atoms, reference_positions)` | `CV_RMSD` |
| `add_drmsd(atom_pairs, ref_distances)` | `CV_DRMSD` |
| `add_contact_map(pairs, *, r0, n=6, m=12, w=1.0)` | `CV_CONTACTMAP`: `r0`, `n`, `m` and `w` are scalars or one value per pair |
| `add_path(atoms, frames, lambda_)` | `CV_PATH`: returns index of *s* (1 to N); *z* (nm²) is at index+1; `lambda_` in nm⁻² |
| `add_position(atom, component)` | `CV_POSITION`: component 0=x, 1=y, 2=z |
| `add_plane(plane_atoms, component=2)` | `CV_PLANE`: component 0=x, 1=y, 2=z of the unit normal of the plane through three atoms. (`add_plane_distance` exists only to raise `NotImplementedError`; point-to-plane distance is not implemented.) |
| `add_projection(atom_a, atom_b, direction)` | `CV_PROJECTION`: projection of r_b − r_a onto a fixed direction `(dx, dy, dz)` |
| `add_dipole(atoms, charges, component=3)` | `CV_DIPOLE`: one charge per atom; component 0=x, 1=y, 2=z, 3=magnitude |
| `add_volume()` | `CV_VOLUME`: read-only, cannot be biased; needs a periodic System |
| `add_cell(component)` | `CV_CELL`: component 0=a, 1=b, 2=c (box-vector lengths only); read-only, cannot be biased; needs a periodic System |
| `add_puckering(ring_atoms, component)` | `CV_PUCKERING`: 5 or 6 ring atoms; 5-ring: 0=amplitude, 1=phase; 6-ring: 0=Q, 1=θ, 2=φ |
| `add_secondary_structure(atoms, subtype, r0=0.08, n=8, m=12)` | `CV_SECONDARY_STRUCTURE`: subtype 0=α, 1=anti-β, 2=para-β; r0 is the switching distance (nm) applied to the distance RMSD from the ideal structure; n, m are switch exponents. For glycine pass HA2 in place of CB |
| `add_pca(atoms, mean_positions, eigenvector)` | `CV_PCA`: projection onto a PC vector; both arrays are (N,3), mean_positions in nm and eigenvector as a dimensionless unit vector, which GLUED does not normalise |
| `add_ermsd(atoms_per_residue, reference_positions, cutoff=2.4)` | `CV_ERMSD`: Bottaro eRMSD for RNA; atoms_per_residue is a list of base-atom triplets, [C2, C4, C6] for pyrimidines and [C2, C6, C4] for purines; `cutoff` is dimensionless |
| `add_energy_cv()` | `CV_ENERGY`: potential energy of the System without any GluedForce (kJ/mol); requires CUDA or OpenCL |
| `add_expression(expr, input_cvs)` | `CV_EXPRESSION`: Lepton algebraic string |
| `addPyTorchCV(model_path, atoms, params)` | `CV_PYTORCH`: TorchScript model; requires CUDA and libtorch. `params` is stored but not passed to the model |

CV type codes run from 1 to 23. See [Collective Variables](collective_variables.md) for parameter layouts and two rules that apply to every method here: add CVs of the same type consecutively, and do not bias volume or cell CVs.

### Bias methods

| Method | Bias type |
|---|---|
| `add_harmonic(cvs, kappa, at, *, periodic=False)` | `BIAS_HARMONIC`: set `periodic` only for expressions that return an angle; dihedrals and puckering phases always wrap |
| `add_upper_wall(cv, at, kappa, n=2, eps=0.0)` | `BIAS_UPPER_WALL`: `V = kappa * (s − at)^n * exp(eps * (s − at))` for `s > at` |
| `add_lower_wall(cv, at, kappa, n=2, eps=0.0)` | `BIAS_LOWER_WALL`: `V = kappa * (at − s)^n * exp(eps * (at − s))` for `s < at` |
| `add_linear(cvs, k)` | `BIAS_LINEAR`: not for angles, whose value jumps at ±π |
| `add_abmd(cvs, kappa, to)` | `BIAS_ABMD`: `kappa` in kJ/mol per CV-unit⁴ |
| `add_moving_restraint(cvs, schedule)` | `BIAS_MOVING_RESTRAINT`: `schedule` is a list of `(step, kappa, at)` |
| `add_opes(cvs, sigma=None, *, gamma=10.0, pace=500, temperature=None, sigma_min=None, max_kernels=100000, mode='metad', adaptive_sigma_stride=None)` | `BIAS_OPES`: `mode` is `'metad'`, `'explore'` or `'fixed_uniform'`. `sigma=None` or `'adaptive'` selects fully adaptive σ, and only then is `adaptive_sigma_stride` (default `10*pace`) accepted. `sigma_min` defaults to 5 % of the smallest `sigma`, which it must not exceed, or to 1e-3 with adaptive σ |
| `add_metad(cvs, sigma, height, pace, *, grid_min, grid_max, bins=100, periodic=False, gamma=None, temperature=None)` | `BIAS_METAD` |
| `add_eds(cvs, target, max_range=None, *, pace=500, temperature=None)` | `BIAS_EDS`: `pace` is the averaging period (at least 2 steps); `max_range` caps one coupling update |
| `add_multithermal(temp_min, temp_max, n_temps=16, *, temp0=None, temps=None, pace=500, spacing='geometric', observation_steps=100, pressure=None)` | `BIAS_OPES_MULTITHERMAL`: adds a `CV_ENERGY` and expands it over a temperature ladder; returns `(energy_cv, bias_index)`. The bias starts after about `observation_steps * pace` steps. Pass `pressure` (bar) for runs with a barostat |

Bias type codes run from 1 to 15. PBMetaD, external grids, OPES-expanded, extended Lagrangian and MaxEnt have no named method; register them with `addBias` (see [Bias Methods](bias_methods.md)).

For multithermal runs, `force.multithermal_uv(context)` evaluates the force at the current positions and returns `(U, V)` (potential energy and total bias in kJ/mol). `glued.reweight_to_temperature(U, V, temp0, temp_target, observable=None, *, pressure=None, volume=None)` turns the collected arrays into `(weights, ess)`, or `(weighted_mean, ess)` when `observable` is given, where `ess` is the Kish effective sample size. At constant pressure, pass `pressure` (bar) and per-frame box `volume` (nm³); without them the result corresponds to a pressure that scales with the target temperature, which is negligible at 1 bar and wrong at hundreds of bar.

### `glued.reinitialize(context, preserveState=True)`

Use this instead of `context.reinitialize(preserveState)`, for example after adding a force to the System. OpenMM's `preserveState` keeps positions, velocities and parameters, but drops bias history so the bias restarts from zero. If you redefined a GLUED force before calling this, its saved history no longer fits and the call raises; the Context remains usable with an empty bias.

All raw `GluedForce` methods (`addCollectiveVariable`, `addBias`, enum constants, ...) remain available on `glued.Force` instances.

---

## gluedplugin.GluedForce  *(low-level)*

Low-level force class. Inherits from `openmm.Force` and attaches to an OpenMM `System` as usual. `glued.Force` inherits from this class.

```python
import gluedplugin as gp
force = gp.GluedForce()
```

### Constructor

```python
GluedForce()
```

Creates an empty force with no CVs or biases.

---

### CV registration

#### `addCollectiveVariable(type, atoms, parameters) → int`

Registers a CV and returns its CV value index (used as input to `addBias`). `CV_PATH` returns the index of `s`; `z` is at `index + 1`.

See [Collective Variables](collective_variables.md) for per-type parameter layouts.

#### `addExpressionCV(expression, inputCVIndices) → int`

Registers an algebraic CV built from existing CVs.

```python
ratio = force.addExpressionCV("cv0 / cv1", [d1, d2])
```

#### `addPyTorchCV(torchScriptPath, atomIndices, parameters) → int`

Registers a TorchScript ML model as a CV (requires CUDA and libtorch).

```python
ml_cv = force.addPyTorchCV("/path/model.pt", [0, 1, 2, 5], [])
```

#### `getNumCollectiveVariables() → int`

Returns the total number of CV output values (`CV_PATH` counts as 2).

#### `getNumCollectiveVariableSpecs() → int`

Returns the number of `addCollectiveVariable`, `addExpressionCV` and `addPyTorchCV` calls.

#### `getCollectiveVariableParameters(idx) → (type, [atoms], [params])`

Returns the type, atom indices and parameters of CV registration `idx`.

---

### Bias registration

#### `addBias(type, cvIndices, parameters, integerParameters) → int`

Registers a bias and returns its 0-based bias index in registration order. See [Bias Methods](bias_methods.md) for per-type parameter layouts.

#### `getNumBiases() → int`

#### `getBiasParameters(idx) → (type, [cvIndices], [params], [intParams])`

Returns the type, CV indices, floating-point parameters and integer parameters of bias registration `idx`.

---

### Configuration

#### `setUsesPeriodicBoundaryConditions(yes: bool)`
#### `usesPeriodicBoundaryConditions() → bool`

Controls whether CV kernels apply the minimum-image convention. Set to `True` for a system with a periodic box. With `False`, pair-based CVs use unwrapped coordinates without minimum image (see [Periodic boundary conditions](collective_variables.md#periodic-boundary-conditions)).

#### `setTemperature(kelvin: float)`
#### `getTemperature() → float`

Stores a temperature on the force (default 300 K). Bias kernels do not read it: each temperature-dependent bias takes its own `kT` in `parameters`, and changing this value does not alter biases already registered. GLUED serializes it with the force, and `OPESConvergenceReporter` reads it for the relative criterion. `glued.Force(temperature=...)` sets it and uses the same temperature to fill in `kT` for named bias methods.

#### `setForceGroup(group: int)`

Assigns this force to a non-default OpenMM force group (0 to 31) so you can read bias energy separately from force-field energy:

```python
force.setForceGroup(1)
bias_energy = ctx.getState(getEnergy=True, groups=1<<1).getPotentialEnergy()
mm_only_energy = ctx.getState(getEnergy=True).getPotentialEnergy() - bias_energy
```

`ReplicaExchange` does not need a separate group; its acceptance test uses the complete potential energy.

---

### Runtime queries

#### `getCurrentCVValues(context) → [float]`

Evaluates this force's force group at the Context's current positions and returns the CV values. Use it when positions may have changed since the last force evaluation, such as right after `setPositions`.

```python
values = force.getCurrentCVValues(context)
phi = values[phi_idx]
```

#### `getLastCVValues(context) → [float]`

Returns the CV values from the most recent force evaluation without re-evaluating anything. Returns NaN before the first evaluation. Use this cheap read inside a stepping loop or reporter.

#### `getLastBias(context) → float`

Returns the total bias energy (kJ/mol) that this force added in the most recent force evaluation, summed over all of its biases. Like `getLastCVValues`, it reads a cached value.

#### `getOPESMetrics(context, biasIndex) → [zed, rct, nker, neff]`

Returns diagnostics for one OPES bias. `biasIndex` is the global index returned by `addBias` or `add_opes`, counted over all biases of the force (not "the n-th OPES bias"). An index referring to another bias type raises.

| Return value | Meaning |
|---|---|
| `zed` | `sum_uprob / (KDEnorm * nker)`: kernel-density normalisation, where `sum_uprob` is the sum of all OPES kernels evaluated at all kernel centres and `KDEnorm` is the sum of deposit weights `exp(V/kT)` (the deposit counter in `'explore'` mode). Equals 1 before the first kernel |
| `rct` | `kT * log(sum_weights / counter)` in kJ/mol: `kT` times the log of the mean deposit weight `exp(V/kT)`. This c(t) reweighting offset levels off as the bias becomes quasi-static |
| `nker` | Number of compressed OPES kernels |
| `neff` | Effective sample size `(1 + Σw)² / (1 + Σw²)` over deposit weights `w = exp(V/kT)` |

#### `getNumOPESDeposits(context, biasIndex) → int`

Returns the number of OPES kernels deposited so far by one OPES bias, including those merged into existing kernels. `nker` from `getOPESMetrics` counts the kernels left after merging.

#### `refreshEnergyCV(context)`

Recopies parameters of all other forces into the energy CV. Call this after `updateParametersInContext()` on another force, because the energy CV uses copies created at Context construction. The force objects in the System must hold the new parameters. Changes via `context.setParameter()` propagate automatically and need no call. The bias state is preserved.

#### `getKernelSigmas(context, biasIndex) → [float]`

Returns the bandwidths of all OPES kernels currently stored by one OPES bias as a flat list of length `nker * numCVs` (kernel index outer, CV index inner). `biasIndex` is the same global index as for `getOPESMetrics`. Returns an empty list before the first deposit.

---

### Bias state (checkpoint / restore)

#### `getBiasState(context=None) → bytes`

Serializes all stateful bias data to `bytes`: MetaD and PBMetaD grids, OPES kernels and statistics, OPES-expanded log Z, ABMD floors, EDS λ and averages, ExtLag s and p, MaxEnt λ, and multithermal ΔF and observation window.

```python
blob = force.getBiasState()          # or force.getBiasState(context)
with open("checkpoint.bin", "wb") as f:
    f.write(blob)
```

Because the bias state lives in the Context's kernels, a Context must exist. Pass `context` explicitly when several Contexts share a System; without it, the force must be bound to exactly one Context. The blob starts with the `GPUS` magic header, a version integer (writes version 3; reads version 2 too), and a hash of the force configuration.

#### `setBiasState(blob: bytes, context=None)`

Restores a previously saved bias state. The force configuration must match the force that wrote the blob (you may raise the OPES kernel capacity). Truncated, extended or mismatched blobs raise and leave the current state untouched. Save an OpenMM checkpoint alongside the bias state, because the blob stores no positions, velocities, box or step count.

```python
with open("checkpoint.bin", "rb") as f:
    force.setBiasState(f.read(), context)
```

Create the Context first, including for a freshly built or deserialized System. For walkers of a `MultiWalkerPool`, use the pool's [`set_bias_state`](multi_gpu.md#restarting-a-pool).

---

### XML serialization

`GluedForce` integrates with OpenMM's XML serialization framework. The XML stores the force definition: CVs, biases, temperature, force group and PBC flag. It does not store accumulated bias state (grids, OPES kernels, λ values); save that with `getBiasState`.

```python
import openmm.app as app

# Save
xml = mm.XmlSerializer.serialize(system)
with open("system.xml", "w") as f:
    f.write(xml)

# Load
with open("system.xml") as f:
    system2 = mm.XmlSerializer.deserialize(f.read())

# Recover the GluedForce from the deserialized system
for i in range(system2.getNumForces()):
    raw_force = system2.getForce(i)
    gsp_force = gp.GluedForce.cast(raw_force)
    if gsp_force is not None:
        force = gsp_force
        break
```

---

### Copying

`copy.copy`, `copy.deepcopy` and `pickle` work on `GluedForce` and `glued.Force`. Like XML serialization, the copy keeps the force definition, belongs to no Context and has no bias state.

---

### Multi-walker sharing

Walkers share a bias through `MultiWalkerPool`, which moves bias-state checkpoints between their Contexts (see the [Multi-GPU guide](multi_gpu.md)).

```python
from MultiGPUManager import MultiWalkerPool
pool = MultiWalkerPool([[ctx0, ctx1]], [[f0, f1]], bias_index=0, sync_interval=500)
pool.run(10000)
pool.close()
```

---

### Helper statics

#### `GluedForce.barrierToGamma(barrier_kJ, kT_kJ) → float`

Converts a PLUMED-style `BARRIER` (kJ/mol) to the biasfactor γ used by `addBias`: `γ = BARRIER / kT`.

#### `GluedForce.kTFromTemperature(T_kelvin) → float`

Computes `kT = R * T` in kJ/mol, with R = 8.314462618 × 10⁻³ kJ/mol/K.

```python
kT  = gp.GluedForce.kTFromTemperature(300.0)   # → 2.494 kJ/mol
gam = gp.GluedForce.barrierToGamma(30.0, kT)   # → 12.03
```

---

---

## OPESConvergenceReporter

Stops an OPES simulation once a stop criterion on the OPES diagnostics is met.

This is a heuristic: "converged" here means the bias has become quiet, not that the free energy is exact. Every criterion inspects only the bias history and cannot detect an unvisited basin; a run trapped behind a high barrier also becomes quiet. Confirm convergence yourself by checking that the CV crossed back and forth between the states of interest several times and by comparing free-energy estimates from different segments of the run.

```python
from OPESConvergenceReporter import OPESConvergenceReporter
```

### Convergence criteria

Select one of three stop criteria with `criterion=`:

| `criterion` | Quantity compared with `tol` at each check | Tol units | Notes |
|---|---|---|---|
| `'rct_relative'` *(default)* | `\|Δrct\| / max(\|rct\|, \|previous rct\|, kT)` | dimensionless, default 0.01 | Relative change of `rct` since the previous check |
| `'neff_rate'`               | `\|late − early\| / (late + early)` | dimensionless, default 0.2 | *early* and *late* are the effective samples gained in the first and second halves of all deposits since the first check. 0 means steady growth; 1 means one half gained nothing. Passing checks must also cover the last fifth of the deposits. Recommended for `mode='explore'`, where `rct` is non-stationary by design |
| `'rct_absolute'`            | `\|Δrct\|` | kJ/mol, default 0.05 | Absolute change of `rct` since the previous check |

The reporter reads `kT` from `force.getTemperature()`.

The two `rct` criteria compare neighbouring checks, so their tolerance applies per `check_interval`. After N checks, `rct` changes by roughly 1/N from one check to the next regardless of interval length; pick an interval covering many deposits (100 or more in a production run).

The criterion counts as met after `min_consecutive_passes` consecutive checks (default 3) fall below `tol`. Checking starts once at least `min_deposits` OPES kernels have been deposited, `min_kernels` kernels remain after merging, and `min_steps` steps have elapsed. Checks with no new deposit since the previous check are skipped. Once the criterion is met, the simulation runs `post_convergence_steps` additional steps before stopping.

### Constructor

```python
OPESConvergenceReporter(
    force, bias_idx=0, *,
    criterion='rct_relative', tol=None,   # criterion and all following arguments are keyword-only
    check_interval=1000,
    min_consecutive_passes=3,
    min_deposits=50, min_kernels=0, min_steps=0,
    post_convergence_steps=50_000,
    file=None, verbose=True,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `force` | GluedForce | required | The force containing the OPES bias |
| `bias_idx` | int | 0 | Global index of the OPES bias returned by `add_opes` or `addBias`, counted over all biases of the force. 0 is valid only when the OPES bias was registered first |
| `criterion` | str | `'rct_relative'` | One of `'rct_relative'`, `'neff_rate'`, `'rct_absolute'` |
| `tol` | float or None | None | Tolerance; `None` selects the criterion's default (see table above) |
| `check_interval` | int | 1000 | Steps between checks; should span many deposits |
| `min_consecutive_passes` | int | 3 | Consecutive passing checks required |
| `min_deposits` | int | 50 | Minimum OPES kernel deposits before checking starts |
| `min_kernels` | int | 0 | Additional minimum number of merged OPES kernels in the table. The table can stay small indefinitely: 30 to 80 kernels are typical for one CV |
| `min_steps` | int | 0 | Minimum step count before checking starts |
| `post_convergence_steps` | int | 50,000 | Additional steps to run after the criterion is met |
| `file` | str, file, or None | None | Log destination; defaults to stdout |
| `verbose` | bool | True | Print one line per check; set `False` for events only |

### Properties

| Property | Type | Description |
|---|---|---|
| `converged` | bool | `True` once the stop criterion has been met `min_consecutive_passes` times in a row (or `force_converge` was called). Does not certify a converged free energy |
| `done` | bool | `True` once post-convergence sampling is also complete |
| `converged_at_step` | int or None | Step index when the criterion was first met |

### Methods

#### `run(simulation, max_steps)`

Attaches the reporter, runs in `check_interval` batches until `done` or `max_steps` is reached, then detaches. Primary usage pattern.

#### `force_converge(simulation)`

Manually marks the run as converged, for example during interactive sessions when external evidence (such as visual inspection of the FES) shows sampling is sufficient. Starts the `post_convergence_steps` window as usual.

#### `describeNextReport(simulation)` / `report(simulation, state)`

Standard OpenMM reporter interface. Attach the reporter manually when you need direct control over the stepping loop.

### Picking a criterion

Start with **`'rct_relative'`** (default) and `tol=0.01`: it is dimensionless, so the same tolerance transfers across systems with different `rct` scales.

For **OPES_METAD_EXPLORE** (`force.add_opes(..., mode='explore')`), prefer **`'neff_rate'`**: the EXPLORE bias is non-stationary by design, so `rct` does not plateau as in standard METAD. A quasi-static bias collects effective samples at a steady rate, which `'neff_rate'` measures. A tolerance of 0.2 lets the two halves differ by a factor of 1.5.

Use `'rct_absolute'` when you want a tolerance in kJ/mol.

### Usage

```python
from OPESConvergenceReporter import OPESConvergenceReporter
import glued

force = glued.Force(pbc=True, temperature=300.0)
phi = force.add_dihedral(PHI_ATOMS)
force.add_opes([phi], sigma=0.05, gamma=10.0, pace=500)
system.addForce(force)

simulation = app.Simulation(topology, system, integrator, platform)
simulation.context.setPositions(positions)

reporter = OPESConvergenceReporter(
    force,
    tol=0.01,                    # dimensionless for the default 'rct_relative'
    check_interval=50_000,       # 100 deposits
    post_convergence_steps=1_000_000,
    file='convergence.log',
    verbose=True,
)
reporter.run(simulation, max_steps=100_000_000)

print(f"Stop criterion met at step {reporter.converged_at_step}")
print(f"Done at step             {simulation.currentStep}")
```

`tol` is in kJ/mol only with `criterion='rct_absolute'` (e.g. `criterion='rct_absolute', tol=0.05`).

**Manual loop** (when you also run other reporters or checkpointing):

```python
simulation.reporters.append(reporter)
simulation.reporters.append(COLVARReporter('colvar.dat', 500, force))

while not reporter.done and simulation.currentStep < 100_000_000:
    simulation.step(50_000)   # one check window (the reporter's check_interval)
```

### Verbose log format

Prints one line per check: step, `rct` (kJ/mol), OPES kernel count, `neff`, displayed signal (effective samples per deposit for `neff_rate`), drift compared with `tol`, and consecutive pass count. `[warmup]` marks checks before warm-up gates pass. Example from a short double-well run (`pace=100`, `check_interval=2500`):

```
step       2500  rct=  -4.4472  nker=   11  neff=     5.9  signal=  -1.0000  drift=     ---  [warmup]
step       5000  rct=  -2.3204  nker=   14  neff=    22.6  signal=  -0.9303  drift=     ---  [warmup]
step       7500  rct=  -1.1990  nker=   17  neff=    35.9  signal=  -0.4807  drift= 0.44957  passes=0/3
step      10000  rct=  -0.9371  nker=   19  neff=    51.1  signal=  -0.3757  drift= 0.10501  passes=0/3
...
step      35000  rct=  -0.0813  nker=   27  neff=   190.0  signal=  -0.0326  drift= 0.00692  passes=2/3
[OPESConvergence] Converged at step 37500 (rct_relative): drift=0.00176 < tol=0.01000 for 3 consecutive checks. Running 10,000 more steps.
step      37500  rct=  -0.0769  nker=   28  neff=   203.3  signal=  -0.0308  drift= 0.00176  passes=3/3  [converged]
...
[OPESConvergence] Post-convergence run complete at step 47500. Total post-convergence steps: 10,000.
```

---

## COLVARReporter

Writes CV values to a PLUMED-compatible `COLVAR` file at regular intervals.

```python
from COLVARReporter import COLVARReporter
```

### Constructor

```python
COLVARReporter(file, reportInterval, force, cvNames=None, append=False)
```

| Parameter | Type | Description |
|---|---|---|
| `file` | str or file | Output path or open file object |
| `reportInterval` | int | Steps between output lines |
| `force` | GluedForce | Force whose CVs to log |
| `cvNames` | list[str] or None | Column headers, one per CV value, unique and without whitespace; defaults to `cv0`, `cv1`, ... |
| `append` | bool | If `True` and `file` is a path, appends to it; writes the header only if the file is empty |

### Output format

```
#! FIELDS time phi psi
  0.00000    -1.23456     2.34567
  1.00000    -1.24512     2.31201
```

Time is in picoseconds. CV values use OpenMM units (nm for distances, rad for angles).

### Usage

```python
force = gp.GluedForce()
# ... add CVs and biases ...
system.addForce(force)

simulation = app.Simulation(...)
simulation.reporters.append(
    COLVARReporter('colvar.dat', 500, force, cvNames=['phi', 'psi'])
)
simulation.step(1_000_000)
```

---

---

## ReplicaExchange

Runs replica exchange between N OpenMM Contexts. Supports H-REUS (Hamiltonian Replica Exchange Umbrella Sampling) and T-REMD (Temperature Replica Exchange MD).

```python
from ReplicaExchange import ReplicaExchange
```

### Constructor

```python
ReplicaExchange(replicas, mode="H-REUS",
                kT=None, temperatures=None,   # keyword-only from here on
                bias_force_group=None,
                scheme="neighbor", seed=None)
```

| Parameter | Description |
|---|---|
| `replicas` | `list[(Context, GluedForce)]`: one entry per replica, ordered along the exchange ladder |
| `mode` | `"H-REUS"` or `"T-REMD"` |
| `kT` | Thermal energy in kJ/mol, required for H-REUS |
| `temperatures` | List of temperatures in K, one per replica, required for T-REMD |
| `bias_force_group` | Accepted for backward compatibility and ignored. The acceptance test always uses each replica's complete potential energy, so the bias needs no separate force group |
| `scheme` | `"neighbor"` (alternating even/odd pairs, standard) or `"all"` (all unique pairs) |
| `seed` | RNG seed for reproducibility |

Every replica's integrator, barostat and `AndersenThermostat` must run at the temperature given by `kT` or `temperatures`. A mismatch above 1 % (`kT`) or 0.1 % (`temperatures`) raises `ValueError`; integrators without a temperature are not checked.

### Acceptance criterion

Both modes use the same test. To propose swapping configurations of replicas `i` and `j`, each Context evaluates its complete potential energy `U` (force field plus all biases) at both configurations:

```
Δ = β_i [ U_i(x_i) - U_i(x_j) + p_i (V_i - V_j) ]
  + β_j [ U_j(x_j) - U_j(x_i) + p_j (V_j - V_i) ]
P_acc = min(1, exp(Δ))
```

`V` is the box volume and `p` is the pressure of the replica's isotropic `MonteCarloBarostat`; pressure terms vanish without a barostat. Any other barostat raises `ValueError`. Each attempt evaluates four energies: both replicas at their own configuration and at the other's.

**H-REUS.** All replicas run at one temperature (`β_i = β_j = 1/kT`) with different bias parameters, such as different harmonic window centres. The force-field parts cancel in pairs, leaving only the difference in bias energies. Identical Hamiltonians give `Δ = 0` and accept every swap.

**T-REMD.** Replicas run at different temperatures (`β_i = 1/(R T_i)`). With a shared static Hamiltonian `U`, the formula reduces to the Sugita-Okamoto form `Δ = (β_i − β_j) (U(x_i) − U(x_j))`, where `U` includes any bias. Replicas with separate history-dependent biases (such as one MetaD grid each) have `U_i ≠ U_j` and use the full formula above.

`ReplicaExchange` rescales velocities by `√(T_new / T_old)` after each accepted swap.

### Methods

#### `run(n_cycles, steps_per_cycle=500)`

Runs `n_cycles` exchange cycles. Each cycle steps every replica by `steps_per_cycle` steps, then proposes swaps. Replicas step sequentially on the calling thread, even on separate GPUs, so one cycle takes the sum of all replicas' run times.

#### `acceptance_rate → float`

Overall fraction of accepted swap proposals across all cycles.

#### `pair_acceptance_rate(i, j) → float`

Acceptance rate for pair (i, j).

#### `sync_bias_state(source_idx, target_indices=None)`

Overwrites the bias state of other replicas with `source_idx`'s state, for example to start all replicas from one learned bias. Hills that targets deposited themselves are lost, so do not use this for multi-walker MetaD; use [`MultiWalkerPool`](multi_gpu.md), which adds every walker's hills.

```python
re.sync_bias_state(0)   # copy replica 0's bias to all others
```

### H-REUS example

```python
from ReplicaExchange import ReplicaExchange
import glued

kT = glued.GluedForce.kTFromTemperature(298.0)   # 2.478 kJ/mol

targets = [-1.8, -1.4, -1.0, -0.6]   # window centres (rad)
replicas = []
for target in targets:
    # Every replica gets its own System holding only its own window. Adding all
    # windows to one shared System would give replica k the sum of windows 0..k.
    system_k = build_system()
    f = glued.Force(pbc=True)
    cv = f.add_dihedral(PHI_ATOMS)
    f.add_harmonic(cv, kappa=30.0, at=target)   # kJ/mol/rad²
    system_k.addForce(f)
    ctx = mm.Context(system_k, mm.LangevinMiddleIntegrator(298, 1.0, 0.002), platform)
    ctx.setPositions(positions)
    replicas.append((ctx, f))

re = ReplicaExchange(replicas, mode="H-REUS", kT=kT, scheme="neighbor", seed=42)
re.run(n_cycles=500, steps_per_cycle=500)
print(f"Acceptance rate: {re.acceptance_rate:.1%}")
```

`build_system()` represents whatever creates a fresh unbiased `System`, such as `forcefield.createSystem(...)` or `copy.deepcopy(base_system)`.

**Window spacing.** Neighbouring windows must overlap. For harmonic windows with force constant κ and spacing d on a flat profile, mean acceptance is `erfc(d·√(κ/kT)/2)`: 32 % for κ = 30 kJ/mol/rad² and d = 0.4 rad above, and 2e-10 for κ = 200 and d = 1. Choose `d ≈ 1.4·√(kT/κ)`.

### T-REMD example

```python
temperatures = [300, 320, 340, 360]
replicas = []
for T in temperatures:
    system_T = build_system()            # one System per replica
    f = glued.Force(pbc=True)
    # ... add CVs and biases ...
    system_T.addForce(f)
    ctx = mm.Context(system_T, mm.LangevinMiddleIntegrator(T, 1.0, 0.002), platform)
    ctx.setPositions(positions)
    replicas.append((ctx, f))

re = ReplicaExchange(replicas, mode="T-REMD", temperatures=temperatures, seed=99)
re.run(n_cycles=200, steps_per_cycle=1000)
```
