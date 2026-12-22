# Changelog

## Unreleased: correctness audits (December 2026)

These changes fix findings from two December 2026 audits of code quality and
scientific correctness. "Before" always refers to the state after the September
audit (commit `29de96a`).

### Results that change

Existing scripts keep running, but these features give different numbers.

- **Secondary structure**: the CV now follows PLUMED's definition. It compares
  each six-residue window with the ideal structure using the RMSD of interatomic
  distances, so the value no longer depends on the molecule's orientation.
  Before, the α-helix and β-sheets of ubiquitin all scored 0.000. The β-sheet
  templates are new averages over hydrogen-bonded strand pairs in
  high-resolution crystal structures (`tools/gen_secstr_templates.py`), fixing
  wrong strand pairing in the old templates. The switch is
  `(1 − (d/r0)^8) / (1 − (d/r0)^12)`; `add_secondary_structure` takes optional `n`
  and `m`. Values from older versions are not comparable.
- **Biases on dihedrals and puckering phases**: walls, ABMD, EDS, moving
  restraints and the extended Lagrangian now measure differences around the
  circle. Before, a wall on a dihedral switched off abruptly at ±π. Harmonic
  restraints wrap these CVs without the `periodic` flag. A wall on a dihedral
  acts on the half circle beyond its threshold.
- **Distances in tilted boxes**: in a rhombic dodecahedron or truncated
  octahedron, pair-based CVs could pick a periodic image that was not the
  nearest one once the distance exceeded about 0.35 box lengths. The value was
  then too long and the force pointed in the wrong direction.
- **CVs on absolute coordinates**: position, RMSD, path, PCA, dipole,
  centre-of-mass distance, gyration, puckering, eRMSD and PyTorch CVs no longer
  jump by a box vector when OpenMM wraps a molecule back into the box. Gyration
  applies no minimum image. Groups must be whole in the coordinates passed to
  `setPositions()`.
- **OPES multithermal observation window**: OPES multithermal now starts with an
  unbiased observation window, by default 100 × `pace` steps as in PLUMED
  (`observation_steps`), and extends it until the energy stops drifting. It
  initialises the free-energy offsets from the window's mean energy. Before,
  offsets started at zero, one temperature took all the weight, and reweighting
  to higher temperatures was wrong by tens to hundreds of kJ/mol.
- **OPES multithermal at constant pressure**: `add_multithermal(pressure=...)`
  includes the pV term, and `reweight_to_temperature(pressure=..., volume=...)`
  reweights at constant pressure. Without this term, a run at 1,500 bar gave an energy
  at 375 K off by 50 kJ/mol and a volume off by 9 %. At 1 bar the term is
  negligible.
- **OPES `fixed_uniform`** uses `ε = exp(−γ)`, so the bias never falls below
  `−γ·kT`, as in PLUMED. Before, the lower limit was −172 instead of −24.9 kJ/mol
  for γ = 10 at 300 K.
- **EDS** averages over `pace` steps (default 500), a new argument of `add_eds`.
  The old wrapper always used a pace of 1. The variance over one step is zero, so
  the coupling never moved. A pace below 2 is rejected.
- **Walls** default to plain polynomial walls (`eps=0`, `V = κ·δⁿ`). The old
  default `eps=1` multiplied the wall by `exp(δ)`, although the docstring
  described PLUMED's `EPS` length scale.
- **The extended Lagrangian** uses a leapfrog step. The old scheme added energy to
  the system, 126 kJ/mol in 80 ps for the documented parameters.
- **MaxEnt with the LAPLACE error model** limits λ after the update instead of
  before it. Before, λ could diverge, reaching 2.7·10⁸ where the limit is 4.7.
- **Adaptive OPES across walkers**: walkers that share OPES with adaptive σ keep
  their own CV statistics. Pooling them made the OPES kernels up to nine times
  too wide when walkers sat in different basins.

### Interface changes

- **`OPESConvergenceReporter`**: `neff_rate` now compares the effective samples
  gained in the two halves of the run (default tolerance 0.2); before, it passed
  at every check with a normal pace. `tol=None` selects a default per criterion.
  Warm-up counts deposits (`min_deposits=50`) instead of merged OPES kernels
  (`min_kernels` now defaults to 0). The reporter skips checks without a new
  deposit.
- **Temperature mismatches raise**: `ReplicaExchange` and `MultiWalkerPool`
  compare replica integrator and barostat temperatures with `kT` or
  `temperatures`.
- **Loading a bias into a walker pool**: use `pool.set_bias_state()`. Loading a
  checkpoint directly into walkers of an existing `MultiWalkerPool` counted its
  hills once per walker and is now refused. `pool.get_bias_state()` and
  `pool.merge()` are new; `merge()` includes hills deposited since the last sync.
- **Checkpoints** are now version 3 (64-bit counters and observation
  window). GLUED still reads version 2.
- **More invalid input is rejected**:
  - switching functions without `r0 > 0` and `m > n > 0` (coordination, contact
    map, secondary structure)
  - secondary-structure atom lists that do not hold whole windows
  - component 2 of a five-membered ring, and dipole components outside 0 to 3
  - a surplus atom in a distance, angle or dihedral, and non-integral atom
    indices
  - volume and cell CVs without a periodic box
  - a MetaD or PBMetaD grid spacing above `sigma`, and `sigma_min` above `sigma`
  - OPES `fixed_uniform` without a positive `sigma`
  - a MaxEnt error type other than 0 or 1
  - non-finite values in a checkpoint
  - an unknown exchange scheme
- **A PyTorch CV in a build without libtorch** fails when the Context is created
  rather than at the first force evaluation.

### Fixes

- **Eight CVs failed on OpenCL**: plane, projection, volume, cell, dipole, PCA,
  puckering and eRMSD stopped at the first step with
  `CL_INVALID_KERNEL_ARGS`. CUDA was unaffected.
- **Energy minimisation with a bad contact**: when a force exceeds the GPU
  buffers' range, OpenMM repeats the evaluation on the CPU platform. GLUED
  previously raised there, so minimising a freshly solvated box failed.
- **Coordination and contact map**: in single and mixed precision the switching
  derivative was wrong by up to 28 % (coordination) and 99 % (contact map) near
  `r = r0`, and far pairs could overflow into forces of −2·10⁹. Non-integer
  exponents are supported. Two different atoms at the same position count as one
  contact.
- **The eRMSD gradient** now includes the rotation of local base frames. Before,
  the relative error was of order 1.
- **The puckering gradient of six-membered rings** is now exact. It was 3 to 8 %
  off.
- **Centre-of-mass distance and gyration** accumulate in double precision
  relative to the first atom. Before, the error reached 10⁻² nm at 100 nm from
  the origin.
- **Angles** close to 0 or π keep full precision.
- **PBMetaD** applies zero force outside a non-periodic grid, as MetaD does.
- **NaN coordinates** with a grid bias give a NaN energy instead of crashing the
  process on CUDA.
- **`Context.loadCheckpoint()`** no longer leaves CVs reading the wrong atoms
  until the next atom reordering.
- **Step rewinding and counters**: rewinding by exactly one step no longer skips
  a bias update, and history biases no longer stop after 2³¹ steps.
- **Context teardown**: destroying a Context after its System no longer writes
  into the freed Force, which corrupted the heap at interpreter exit.
- **Double-precision storage**: force constants and centres are stored in double
  precision, and the coordination CV no longer rounds positions to single
  precision in double-precision mode.
- **Initial CV values**: `getLastCVValues` returns NaN instead of random memory
  before the first evaluation.
- **Python force lifecycle**: `GluedForce.cast` transfers ownership correctly;
  `copy` and `pickle` work.
- **A failed Context creation** leaves no trace in the force.
- **Loading the plugins** no longer adds a second "CUDA" entry to the platform list.
- **The libtorch build** compiles, and loaded models have their parameters frozen.

### Speed

Cost added per step, RTX 2070 SUPER, mixed precision:

| CV | Before | Now |
|---|---|---|
| Coordination, 1,000 × 10,000 atoms | 10.7 s | 10 ms |
| Coordination, 100 × 1,000 atoms | 57 ms | 0.8 ms |
| Centre-of-mass distance, 10,000 + 10,000 atoms | 2.5 ms | 0.12 ms |
| Gyration, 5,000 atoms | 2.5 ms | 0.09 ms |

### Added

- `glued.reinitialize(context)` keeps the bias, which
  `Context.reinitialize(preserveState=True)` drops.
- `refreshEnergyCV(context)` updates the energy CV after
  `updateParametersInContext()` on another force.
- `getNumOPESDeposits(context, bias_index)` returns the number of OPES deposits.
- `glued.Force` accepts OpenMM Quantities and NumPy numbers.

### Tests and documentation

- `tests/test_force_consistency.py` compares the force of every CV and bias with
  a numerical derivative of the energy on irregular geometries in rectangular and
  tilted boxes. `test_audit_fixes.py`, `test_audit_fixes_2.py` and
  `test_walker_pool_and_exchange.py` cover the changes above.
- End-to-end tests on a solvated peptide no longer need a dataset that is not in
  the repository; `tests/peptide_system.py` builds the system. Several had
  passed parameters in the wrong order or called removed methods, hidden while
  they were skipped.
- Three numerical tests were scripts that `pytest` never collected; they are
  pytest tests now.
- CI runs the numerical tests on the CPU through PoCL. `GLUED_TEST_PLATFORM`
  selects the platform for a test run.
- `scripts/run_tests.sh` tests the build tree and installs into the active
  environment only with `--install`.
- Documentation now matches the code. Three broken examples were fixed: the
  H-REUS windows were nine standard deviations apart and never exchanged, the
  external-bias example deepened wells instead of filling them, and
  `ReplicaExchange.sync_bias_state` is not a way to run multi-walker MetaD.
- Removed the unused `python/setup.py`.

### Known limitations

- `BIAS_OPES_EXPANDED` uses fixed weights and does not learn per-state free
  energies.
- The extended-Lagrangian variable has no thermostat.
- Walkers that share OPES pass one state from walker to walker; OPES kernels
  deposited at the same time are not merged.
- CV gradients are stored in single precision in every precision mode.
- A molecule split across the periodic box in the coordinates given to
  `setPositions()` is not reassembled.
- `getState(getParameterDerivatives=True)` leaves out the contribution of a bias
  on the energy CV.
- A `CustomIntegrator` without `addUpdateContextState()` deposits nothing and
  gives no error.
- HIP is not supported, and nothing was tested on more than one GPU.

## Unreleased: correctness audit (September 2026)

Fixes for the findings of the September 2026 audit.

### Interface and behaviour changes

- **Checkpoints** are version 2. Blobs store everything needed to
  continue an OPES run exactly (normalisation, weight sums, deposit count,
  learned bandwidths) plus a hash of the force configuration. Version 1 blobs
  cannot be restored, and a rejected blob leaves the current state untouched.
  `getBiasState(context)` and `setBiasState(blob, context)` take an optional
  Context; the Context-free form requires exactly one live Context.
- **Multi-walker API**: `getMultiWalkerPtrs` and `setMultiWalkerPtrs` are
  removed. Walkers share a bias through `MultiWalkerPool`, which merges
  MetaD and PBMetaD grid increments every `sync_interval` steps and passes
  OPES-family state from walker to walker one step at a time. `sync_interval=0`
  leaves walkers independent.
- **Bias history updates**: GLUED commits bias history once per step at the
  current coordinates. Energy queries, minimisation and rejected trial moves no
  longer alter OPES, ABMD or extended-Lagrangian history. Custom integrators
  must call `addUpdateContextState()` once per step. GLUED invalidates cached
  forces when the bias potential changes.
- **Early validation**: `addBias` validates parameter layouts, strides, grid
  sizes and finiteness; GLUED checks CV definitions against the System at
  Context creation. Native exceptions surface as Python `RuntimeError`.
- **Periodic OPES**: OPES on dihedral and puckering-phase CVs is periodic, and
  adaptive bandwidth follows PLUMED's OPES_METAD recurrence. Deposition
  continues while merging is possible when the OPES kernel table is full; an
  unmergeable deposit into a full table raises instead of being dropped
  silently.
- **OPES diagnostics** take the global bias index returned by `add_opes`.
- **Replica exchange** evaluates all four cross energies, including every bias
  and the pressure-volume term for isotropic NPT; `bias_force_group` is no
  longer needed. Unsupported barostats are rejected.

### Fixes

- **Energy and expression CVs**: the energy CV follows global parameter changes
  and excludes all GluedForces from its inner Context. Expression CVs see
  current energy and PyTorch CV values.
- **Grid biases** apply zero force outside a non-periodic grid.
- **Path CVs** no longer collapse far from the reference frames.
- **XML serialization** keeps the force name.
- **Step indices** are 64-bit integers.

### Tests

- The test suite collects in a fresh checkout (missing datasets skip).
- The Reference platform is no longer used as a silent fallback for numerical
  tests.
- CTest runs the pytest suite, and `tests/test_audit_regressions.py` covers the
  findings above.
