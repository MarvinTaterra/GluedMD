# Collective Variables

Register all CVs before you create the OpenMM `Context`. Each call returns the CV value index, an integer used to refer to that CV when registering biases.

**Recommended**: use named methods on `glued.Force`:

```python
import glued
force = glued.Force(pbc=True, temperature=300.0)
cv_idx = force.add_distance([0, 5])   # plain Python list, no mm.vectori()
```

**Low-level**: use `addCollectiveVariable` directly (also works on `glued.Force`):

```python
import gluedplugin as gp
cv_idx = force.addCollectiveVariable(gp.GluedForce.CV_DISTANCE, [0, 5], [])
```

`CV_PATH` produces two consecutive output values (`s` and `z`). `addCollectiveVariable` returns the index of `s`; `z` is at `s_index + 1`.

Units follow OpenMM conventions: distances in nm, angles in radians, energies in kJ/mol.

### Restrictions

- **Add CVs of the same kind one after another**: all CVs of one type must occupy consecutive value indices. `distance, distance, angle` works; `distance, angle, distance` makes Context creation fail with "CVs of the same kind must be added contiguously". Expression and PyTorch CVs need not be grouped with each other, but placing one between two CVs of another kind splits that kind's run. Add each built-in type as one block, then add expression and PyTorch CVs (an expression must follow its inputs anyway).
- **`CV_VOLUME` and `CV_CELL` are read-only**: they have no force path, so you can log them but not bias them. Context creation fails if a bias references either CV or an expression CV that depends on one.
- **Late validation**: most checks (atom indices, parameter counts, component values) run at Context creation, not when you add the CV. A bad CV definition surfaces as an exception from the `Context` constructor.
- **Single-precision CV gradients**: GLUED stores CV gradients in single precision in every precision mode (single, mixed and double). Bias forces therefore carry a relative error of about 1e-7 even in double precision.

### Periodic boundary conditions

With a cutoff nonbonded method, OpenMM moves molecules back into the periodic box from time to time, by whole box vectors. GLUED evaluates CVs so that these shifts do not appear in their values:

- **Pair-based CVs** (distance, angle, dihedral, coordination, DRMSD, contact map, plane, projection, secondary structure): use the minimum-image convention when the force has `pbc=True` (`setUsesPeriodicBoundaryConditions(True)`). GLUED finds the shortest image in tilted boxes too (truncated octahedron, rhombic dodecahedron) at any distance. With `pbc=False`, they use the unwrapped coordinates described below.
- **CVs on absolute coordinates or a whole group** (position, RMSD, path, PCA, dipole, centre-of-mass distance, gyration, puckering, eRMSD, PyTorch): evaluated on unwrapped coordinates, starting from the coordinates you passed to `context.setPositions()` and followed continuously from there. A position CV keeps growing when its atom leaves the box, and an RMSD to a fixed reference does not jump by a box length.
- **`CV_COM_DISTANCE` and `CV_GYRATION`**: `CV_COM_DISTANCE` computes both centres of mass from unwrapped coordinates and, with `pbc=True`, applies the minimum image to the vector between them. `CV_GYRATION` applies no minimum image.

Two consequences follow:

- Every group must be whole in the coordinates passed to `setPositions()` or `setState()`. GLUED does not reassemble a molecule split across the periodic box in those coordinates. For a multi-molecule group (two chains, or a ligand and its pocket), supply the intended periodic image of each molecule.
- `setPositions()` restarts unwrapping from the new coordinates. When continuing from a saved `State`, save it with `enforcePeriodicBox=False`; otherwise position, RMSD, path and PCA values can differ by a box vector from the previous run. `loadCheckpoint()` restores unwrapping exactly.

---

## CV_DISTANCE (1)

Euclidean distance between two atoms, with optional minimum image.

| Argument | Value |
|---|---|
| `atoms` | `[atom_a, atom_b]` |
| `parameters` | `[]` |

```python
d = force.add_distance([0, 5])
```

---

## CV_ANGLE (2)

Angle at the central atom formed by three atoms (a, b, c), in radians ∈ [0, π].

| Argument | Value |
|---|---|
| `atoms` | `[atom_a, atom_b, atom_c]`: b is the vertex |
| `parameters` | `[]` |

```python
ang = force.add_angle([2, 4, 6])
```

---

## CV_DIHEDRAL (3)

Torsion angle defined by four atoms, in radians ∈ (−π, π].

| Argument | Value |
|---|---|
| `atoms` | `[atom_a, atom_b, atom_c, atom_d]` |
| `parameters` | `[]` |

```python
phi = force.add_dihedral([4, 6, 8, 14])
```

---

## CV_COM_DISTANCE (4)

Distance between the centres of mass of two atom groups. GLUED computes each centre of mass from unwrapped coordinates, so a group may span more than half the periodic box. With `pbc=True`, it reduces the vector between the two centres to its minimum image (see [Periodic boundary conditions](#periodic-boundary-conditions)).

| Argument | Value |
|---|---|
| `atoms` | `[a0, ..., a_{n1-1}, b0, ..., b_{n2-1}]`: group 1 then group 2 atom indices |
| `parameters` | `[n1]`: group 1 size; GLUED reads masses from the OpenMM System |

```python
# Group 1: atoms 0,1,2 (mass 12 each); Group 2: atoms 5,6 (mass 14 each)
atoms = [0, 1, 2, 5, 6]
com_d = force.addCollectiveVariable(gp.GluedForce.CV_COM_DISTANCE, atoms, [3])
```

---

## CV_GYRATION (5)

Mass-weighted radius of gyration of an atom group, computed from unwrapped coordinates with no minimum image (see [Periodic boundary conditions](#periodic-boundary-conditions)). The group must be whole in the starting coordinates.

| Argument | Value |
|---|---|
| `atoms` | `[atom_0, atom_1, ..., atom_{N-1}]` |
| `parameters` | `[]`: GLUED reads masses from the OpenMM System |

```python
atoms  = list(range(10))
rg = force.addCollectiveVariable(gp.GluedForce.CV_GYRATION, atoms, [])
```

---

## CV_COORDINATION (6)

Smooth coordination number between two groups using a switching function:

`CN = Σ_{i∈G1} Σ_{j∈G2} [ 1 − (r_ij/r0)^n ] / [ 1 − (r_ij/r0)^m ]`

| Argument | Value |
|---|---|
| `atoms` | `[n1, a0...a_{n1-1}, b0...b_{n2-1}]`: group 1 size header followed by atom indices (differs from COM_DISTANCE) |
| `parameters` | `[r0, n, m]`: switching distance (nm), numerator exponent, denominator exponent. Requires `r0 > 0`, `n > 0` and `m > n` |

```python
# 3 atoms in group 1, 4 in group 2; r0=0.35 nm, n=6, m=12
atoms = [3, 0, 1, 2, 5, 6, 7, 8]
cn = force.addCollectiveVariable(gp.GluedForce.CV_COORDINATION, atoms, [0.35, 6.0, 12.0])

# Same CV with the named method, which writes the group-size header for you
cn = force.add_coordination([0, 1, 2], [5, 6, 7, 8], r0=0.35, n=6, m=12)
```

At `r = r0`, the switching function equals `n/m`; it is not cut off there. PLUMED's `D_0` offset is not implemented.

An atom listed in both groups is not paired with itself. Two different atoms at the exact same position count as one full contact.

GLUED evaluates every pair at every step with no neighbour list, so cost scales as `n1 × n2`. Groups of 1,000 and 10,000 atoms take about 10 ms per step on an RTX 2070 SUPER in mixed precision.

---

## CV_RMSD (7)

Unweighted positional RMSD from reference coordinates, with no rotational or translational fit: the value changes when the molecule translates or rotates. GLUED evaluates it on unwrapped coordinates (see [Periodic boundary conditions](#periodic-boundary-conditions)), so it does not jump when OpenMM wraps the molecule into the box. Place the reference in the same frame as the coordinates passed to `setPositions()`. The same holds for `CV_PATH`.

| Argument | Value |
|---|---|
| `atoms` | `[atom_0, ..., atom_{N-1}]` |
| `parameters` | `[x0_0, y0_0, z0_0, x0_1, y0_1, z0_1, ...]`: reference positions in nm (row-major, xyz per atom) |

```python
ref_pos = [0.1, 0.2, 0.3,  0.4, 0.5, 0.6]  # 2 atoms × xyz
atoms   = [0, 1]
rmsd = force.addCollectiveVariable(gp.GluedForce.CV_RMSD, atoms, ref_pos)
```

---

## CV_EXPRESSION (8)

Algebraic function of other CVs, differentiated symbolically with Lepton. Use `addExpressionCV` instead of `addCollectiveVariable`.

```python
d1 = force.add_distance([0, 1])
d2 = force.add_distance([2, 3])
ratio = force.add_expression("cv0 / cv1", [d1, d2])
```

The expression string binds `cv0`, `cv1`, ... to `inputCVIndices` in order. Any algebraic expression supported by Lepton (including `sin`, `cos`, `exp`, `log`, `sqrt`, `min`, `max`, `step`) works.

GLUED never treats an expression CV as periodic, even when it returns an angle (see [Periodic CVs](bias_methods.md#periodic-cvs)).

---

## CV_PYTORCH (9)

TorchScript model evaluated on the GPU. The model receives atom positions as a `[N, 3]` float32 tensor in nm and must return a scalar.

> Requires: CUDA platform built with `libtorch` (`GLUED_HAS_TORCH`).

```python
pt_idx = force.addPyTorchCV(
    "/path/to/model.pt",   # TorchScript model (model.save())
    [0, 1, 2, 5, 6],       # atom indices fed to the model
    []                      # parameters: stored, but not passed to the model
)
```

The model's output is the CV value, and GLUED computes forces by automatic differentiation through the model.

GLUED passes only the position tensor to the model. It stores and serializes `parameters` with the CV but never passes them to the model, so bake any hyperparameters into the TorchScript file.

---

## CV_PATH (10)

Path collective variable (Branduardi et al. 2007). Defines a progress coordinate `s` along `N` reference frames (2 to 128), from 1 (first frame) to `N` (last frame), and the squared distance `z` from the path in nm². Returns two CV values: `s` at the returned index and `z` at `index + 1`.

| Argument | Value |
|---|---|
| `atoms` | `[atom_0, ..., atom_{n-1}]` |
| `parameters` | `[lambda, N, x0_f0, y0_f0, z0_f0, ..., x_{n-1}_f{N-1}, y_{n-1}_f{N-1}, z_{n-1}_f{N-1}]`: λ in nm⁻², frame count, then reference positions row by row (atom-major within each frame) |

Let `d_k = (1/n)·Σ_i |r_i − r_i^(k)|²` be the mean squared displacement of the `n` atoms from frame `k` without fitting. Then `s = Σ_k k·exp(−λ·d_k) / Σ_k exp(−λ·d_k)` and `z = −(1/λ)·log Σ_k exp(−λ·d_k)`. A common choice is `λ = 2.3 / d`, where `d` is the mean squared displacement between neighbouring frames.

```python
s_idx = force.addCollectiveVariable(
    gp.GluedForce.CV_PATH,
    [0, 1, 2],          # 3-atom path
    [100.0, 3,          # lambda=100, 3 frames
     0.1,0.2,0.3,       # frame 0, atom 0
     0.4,0.5,0.6,       # frame 0, atom 1
     0.7,0.8,0.9,       # frame 0, atom 2
     # ... frames 1 and 2 ...
    ]
)
z_idx = s_idx + 1
```

---

## CV_POSITION (11)

Cartesian coordinate of a single atom along one axis. GLUED reports the unwrapped coordinate (see [Periodic boundary conditions](#periodic-boundary-conditions)): it does not fold the coordinate back into the periodic box, so the value keeps growing as the atom diffuses out.

| Argument | Value |
|---|---|
| `atoms` | `[atom]` |
| `parameters` | `[component]`: 0 = x, 1 = y, 2 = z |

```python
x_pos = force.add_position(0, component=0)   # component: 0=x, 1=y, 2=z
```

---

## CV_DRMSD (12)

Distance RMSD between the current pairwise distances and a reference set.

| Argument | Value |
|---|---|
| `atoms` | `[a0, b0, a1, b1, ..., a_{P-1}, b_{P-1}]`: flat list of P atom pairs |
| `parameters` | `[ref_d0, ref_d1, ..., ref_d_{P-1}]`: reference distances in nm |

```python
# 3 pairs: (0,1), (1,2), (0,2)
atoms = [0, 1, 1, 2, 0, 2]
refs  = [0.15, 0.15, 0.21]
drmsd = force.addCollectiveVariable(gp.GluedForce.CV_DRMSD, atoms, refs)
```

---

## CV_CONTACTMAP (13)

Weighted sum of switching-function contact indicators over atom pairs.

For each pair `(i, j)`:

`CV = Σ w_ij * { [1−(r_ij/r0_ij)^n_ij] / [1−(r_ij/r0_ij)^m_ij] }`

| Argument | Value |
|---|---|
| `atoms` | `[a0, b0, a1, b1, ...]`: flat pair list |
| `parameters` | `[r0, n, m, w]` per pair (4 values per pair): switching distance (nm), numerator exponent, denominator exponent, weight. Requires `r0 > 0`, `n > 0` and `m > n` |

```python
atoms  = [0, 5, 1, 6]   # 2 pairs
params = [
    0.35, 6.0, 12.0, 1.0,   # pair 0: r0, n, m, weight
    0.35, 6.0, 12.0, 1.0,   # pair 1
]
cmap = force.addCollectiveVariable(gp.GluedForce.CV_CONTACTMAP, atoms, params)

# Named method: r0, n, m and w are scalars or one value per pair
cmap = force.add_contact_map([0, 5, 1, 6], r0=0.35, n=6, m=12, w=1.0)
```

There is no per-pair reference value; PLUMED's reference offset for contact maps is not implemented.

---

## CV_PLANE (14)

One Cartesian component of the unit normal of the plane through three atoms:

`n̂ = (r_b − r_a) × (r_c − r_a) / |(r_b − r_a) × (r_c − r_a)|`

The value is dimensionless in [−1, 1]. Swapping two atoms flips its sign. This CV is not a point-to-plane distance: that is not implemented, and `add_plane_distance` raises `NotImplementedError`.

| Argument | Value |
|---|---|
| `atoms` | `[a, b, c]`: the three atoms defining the plane |
| `parameters` | `[component]`: 0 = n̂_x, 1 = n̂_y, 2 = n̂_z |

```python
normal_z = force.add_plane([0, 1, 2], component=2)   # component defaults to 2
```

---

## CV_PROJECTION (15)

Projection of the vector between two atoms onto a fixed direction in space:

`CV = (r_b − r_a) · d̂`

You supply a fixed direction. GLUED normalises it internally; it does not follow any atoms.

| Argument | Value |
|---|---|
| `atoms` | `[atom_a, atom_b]`: vector is r_b − r_a |
| `parameters` | `[dx, dy, dz]`: fixed direction of any non-zero length |

```python
# z-component of the vector from atom 0 to atom 1
proj = force.add_projection(0, 1, [0.0, 0.0, 1.0])
```

---

## CV_PUCKERING (16)

Ring-puckering coordinate for 5-membered (furanose) and 6-membered (pyranose) rings only.

- **6-membered rings**: Cremer-Pople coordinates: total amplitude `Q` (nm), polar angle `θ` ∈ [0, π] and azimuthal angle `φ` ∈ (−π, π].
- **5-membered rings**: torsion-based pseudorotation of Huang et al. (2014), matching PLUMED rather than Cremer-Pople. Let `v1` be the torsion of ring atoms 1-2-3-4 and `v3` the torsion of ring atoms 3-4-0-1 (positions in the atom list, counted from 0). Then `Zx = (v1 + v3) / (2 cos(4π/5))`, `Zy = (v1 − v3) / (2 sin(4π/5))`, amplitude is `√(Zx² + Zy²)` (radians), and phase is `atan2(Zy, Zx)` ∈ (−π, π].

| Argument | Value |
|---|---|
| `atoms` | `[C1, C2, C3, C4, C5]` or `[C1, C2, C3, C4, C5, C6]`: ring atoms in ring order. Angles depend on the starting atom and direction around the ring |
| `parameters` | `[ring_size, component]`: `ring_size` is 5 or 6 and must equal the atom count. 5-ring component: 0 = amplitude, 1 = phase. 6-ring component: 0 = Q, 1 = θ, 2 = φ |

```python
# 6-membered ring, azimuthal angle φ
phi_cp = force.addCollectiveVariable(
    gp.GluedForce.CV_PUCKERING,
    [0, 1, 2, 3, 4, 5],  # ring atoms
    [6.0, 2.0]           # ring_size=6, component=φ
)

# 5-membered ring, pseudorotation phase (the named method fills in ring_size)
phase = force.add_puckering([10, 11, 12, 13, 14], component=1)
```

Gradients are exact for both ring sizes. Component 2 is rejected for a 5-ring.

---

## CV_DIPOLE (17)

Dipole moment of an atom group, or one component of it, in e·nm.

| Argument | Value |
|---|---|
| `atoms` | `[atom_0, ..., atom_{N-1}]` |
| `parameters` | `[q_0, q_1, ..., q_{N-1}, component]`: one charge per atom (e), followed by the component last: 0 = x, 1 = y, 2 = z, 3 = magnitude |

```python
dip_z = force.addCollectiveVariable(
    gp.GluedForce.CV_DIPOLE,
    [0, 1, 2],
    [-0.5, 0.25, 0.25, 2.0]   # charges, then component=z
)

# Named method; component defaults to 3 (magnitude)
dip = force.add_dipole([0, 1, 2], [-0.5, 0.25, 0.25])
```

GLUED uses the charges you pass here; it does not read charges from the System's `NonbondedForce`. If the charges do not sum to zero, GLUED subtracts the mean charge from each atom first, as PLUMED does.

---

## CV_VOLUME (18)

Simulation box volume in nm³. Takes no atoms or parameters. The System must be periodic.

```python
vol = force.add_volume()
```

This CV is read-only: you can log it, not bias it (see [Restrictions](#restrictions)).

---

## CV_CELL (19)

Length of one vector of the simulation box, in nm. The System must be periodic.

| Argument | Value |
|---|---|
| `atoms` | `[]` |
| `parameters` | `[component]`: 0 = \|a\|, 1 = \|b\|, 2 = \|c\|. Only these three are accepted; cell angles (components 3 to 5) are rejected with "invalid cell component" |

```python
cell_c = force.addCollectiveVariable(gp.GluedForce.CV_CELL, [], [2.0])
cell_a = force.add_cell(0)
```

Like `CV_VOLUME`, this CV is read-only: you can log it, not bias it (see [Restrictions](#restrictions)).

---

## CV_SECONDARY_STRUCTURE (20)

Number of backbone segments that match an ideal α-helix, antiparallel β-sheet or parallel β-sheet. Follows PLUMED's `ALPHARMSD`, `ANTIBETARMSD` and `PARABETARMSD` with their default `TYPE=DRMSD`.

Each window of 30 backbone atoms (6 residues) is compared with the ideal structure by the distance RMSD:

`d = sqrt( (1/P) * Σ_pairs (r_ij − r_ij_ref)² )`

over the `P` atom pairs whose reference distance exceeds 0.17 nm, which excludes directly bonded atoms. Because only distances enter, the value is invariant under rotation and translation, and with `pbc=True` the distances are minimum-image. Parallel sheets have two registers; GLUED compares each window with both and uses the smaller `d`. The CV sums the switching function over all windows:

`s(d) = (1 − (d/r₀)ⁿ) / (1 − (d/r₀)ᵐ)`, with `n = 8` and `m = 12` by default.

A matching window contributes 1, so the CV counts matching segments.

**Templates.** GLUED uses its own templates rather than PLUMED's tables. The α-helix uses standard bond geometry with φ/ψ = −57°/−47°. The β-sheets are averages over hydrogen-bonded strand pairs from high-resolution crystal structures, generated by `tools/gen_secstr_templates.py`. The distance RMSD between GLUED's and PLUMED's templates is 0.01 nm (α), 0.02 nm (antiparallel) and 0.02 to 0.03 nm (parallel). A near-ideal segment scores the same in both codes; one near the switching distance differs in the second decimal place.

| Argument | Value |
|---|---|
| `atoms` | flat list of backbone atoms, 5 per residue in order: N, CA, CB, C, O. Glycine has no CB; pass its HA2 |
| `parameters` | `[subtype, r0]` or `[subtype, r0, n, m]`: `subtype` is 0 = α-helix, 1 = antiparallel β, 2 = parallel β (any other value is rejected); `r0` is the switching distance in nm (PLUMED default 0.08); `n` and `m` are switch exponents with `m > n > 0` |

**Atom requirements:**
- α-helix (`subtype=0`): 5 atoms per residue for at least 6 consecutive residues (30 atoms). Windows overlap and advance by one residue, giving `R − 5` windows for `R` residues.
- β-sheet (`subtype=1,2`): each block of 30 atoms is one window made of two three-residue strands (15 atoms each). You select the strand pairs; GLUED does not search for them as PLUMED does.
- The atom list must hold a whole number of windows; a list with leftover atoms is rejected.

```python
# Alpha-helix score for a 10-residue segment (50 atoms, 5 windows)
backbone = [N0, CA0, CB0, C0, O0,  N1, CA1, CB1, C1, O1, ...]  # 50 atoms
helix = force.add_secondary_structure(backbone, subtype=0, r0=0.08)

# Antiparallel β-sheet: two 3-residue strands (30 atoms, 1 window)
beta = force.add_secondary_structure(backbone30, subtype=1, r0=0.08)

# Other switch exponents
helix66 = force.add_secondary_structure(backbone, subtype=0, r0=0.1, n=6, m=12)
```

Earlier versions compared each window with the template using a translation-only fitted RMSD (which depended on orientation in the lab frame) and a 6/12 switch, and their β templates had the wrong strand pairing and scored real sheets close to 0. Values from those versions are not comparable with the current ones.

---

## CV_PCA (21)

Projection of `(position − mean)` onto a principal-component vector:

`CV = Σ_a (r_a − μ_a) · v_a`

| Argument | Value |
|---|---|
| `atoms` | `[atom_0, ..., atom_{N-1}]` |
| `parameters` | `[μ_x0, μ_y0, μ_z0, ..., μ_x{N-1}, μ_y{N-1}, μ_z{N-1}, v_x0, v_y0, v_z0, ..., v_x{N-1}, v_y{N-1}, v_z{N-1}]`: mean structure first (3N values), then unit eigenvector (3N values) |

The named method builds the flat parameter list from separate mean and eigenvector arrays:

```python
import numpy as np

atoms = [0, 1, 2, 3]                         # 4 CA atoms
mean  = np.array([[0.1,0.2,0.3],              # mean positions, nm
                  [0.4,0.5,0.6],
                  [0.7,0.8,0.9],
                  [1.0,1.1,1.2]])
ev    = np.array([[0.5, 0.5, 0.0],            # unit PC vector
                  [-0.5, 0.5, 0.0],
                  [0.0, 0.0, 1.0],
                  [0.0, 0.0, 0.0]])
ev   /= np.linalg.norm(ev)                    # ensure unit length

pc1 = force.add_pca(atoms, mean, ev)
```

Low-level form (mean first, then eigenvector, each of length 3N):

```python
params = mean.ravel().tolist() + ev.ravel().tolist()  # mean first, then ev
pc1 = force.addCollectiveVariable(gp.GluedForce.CV_PCA, atoms, params)
```

---

## CV_ERMSD (22)

Bottaro eRMSD is an RNA structural similarity metric based on relative nucleotide frame orientations (Bottaro et al. 2014, *Nucleic Acids Res.* 42:13306). The gradient is exact and includes the rotation of the local frames.

Each residue is represented by three base atoms, matching Bottaro's definition and PLUMED: C2, C4, C6 for pyrimidines (C, U, T) and C2, C6, C4 for purines (A, G), in that order. Order matters because the first two atoms fix the axes of the residue's local frame. GLUED builds a local frame per residue and computes 4D G-vectors between all ordered residue pairs. The parameter list holds pre-computed reference G-vectors; `add_ermsd` computes them for you.

| Argument | Value |
|---|---|
| `atoms` | flat atom list, 3 atoms per residue: `[C2₀, C4₀, C6₀, ...]` for a pyrimidine, `[C2₀, C6₀, C4₀, ...]` for a purine |
| `parameters` | `[N, cutoff, G₀₁_0, G₀₁_1, G₀₁_2, G₀₁_3, G₀₂_0, ..., G_{N-1,N-2}_3]`: residue count (2 to 64), dimensionless cutoff, then 4×N×(N−1) pre-computed G-vector components |

Use `add_ermsd`; the raw parameter list requires computing Bottaro G-vectors yourself:

```python
# 3 RNA residues; atoms per residue: [C2, C4, C6] (pyrimidine) or [C2, C6, C4] (purine)
atoms_per_residue = [[0, 1, 2],   # residue 0
                     [3, 4, 5],   # residue 1
                     [6, 7, 8]]   # residue 2

# reference_positions: any indexable structure giving (x, y, z) in nm
ermsd = force.add_ermsd(
    atoms_per_residue,
    reference_positions=ref_pos,  # e.g. np.array of shape (N_atoms, 3)
    cutoff=2.4,                   # dimensionless, Bottaro default
)
```

`cutoff` (default 2.4) is dimensionless, not a distance in nm. GLUED compares it with the length of the scaled centroid separation `r̃ = (x/0.5 nm, y/0.5 nm, z/0.3 nm)` expressed in the first residue's local frame. A pair contributes only when `|r̃| < cutoff`.

---

## CV_ENERGY (23)

Total potential energy of the System in kJ/mol without the bias: the sum of every force in the System except GluedForces. Takes no atoms and no parameters. OPES multithermal expands this CV (see [BIAS_OPES_MULTITHERMAL](bias_methods.md#bias_opes_multithermal-15)).

```python
energy = force.add_energy_cv()
# low-level: force.addCollectiveVariable(gp.GluedForce.CV_ENERGY, [], [])
```

Requires the CUDA or OpenCL platform.

- GLUED computes this energy from copies of the System's forces created at Context construction. Call `force.refreshEnergyCV(context)` after `updateParametersInContext()` on another force. Global parameters changed with `context.setParameter()` propagate to the copies automatically.
- `getState(getParameterDerivatives=True)` returns derivatives of the unbiased energy; it excludes the contribution of any bias on this CV.
