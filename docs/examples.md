# Examples

These recipes assume you already have an OpenMM `System`, `Topology` and starting `positions`. Distances are in nm, angles in radians and energies in kJ/mol.

```python
import openmm as mm
import openmm.app as app
import glued
from COLVARReporter import COLVARReporter
```

---

## Well-tempered Metadynamics on a dihedral

```python
PHI = [4, 6, 8, 14]   # φ backbone atoms (0-based)

force = glued.Force(pbc=True, temperature=300.0)
phi = force.add_dihedral(PHI)

force.add_metad(
    phi, sigma=0.35, height=1.0, pace=500,
    grid_min=-3.14159, grid_max=3.14159,
    bins=360, periodic=True, gamma=15.0,
)
system.addForce(force)

integ = mm.LangevinMiddleIntegrator(300, 1.0, 0.002)
simulation = app.Simulation(topology, system, integ,
                             mm.Platform.getPlatformByName("CUDA"))
simulation.context.setPositions(positions)
simulation.reporters.append(
    COLVARReporter('colvar.dat', 500, force, cvNames=['phi'])
)
simulation.step(10_000_000)
```

---

## 2-D Metadynamics (φ/ψ Ramachandran)

```python
PHI = [4, 6,  8, 14]
PSI = [6, 8, 14, 16]

force = glued.Force(pbc=True, temperature=300.0)
phi = force.add_dihedral(PHI)
psi = force.add_dihedral(PSI)

force.add_metad(
    [phi, psi], sigma=0.35, height=0.5, pace=500,
    grid_min=-3.14159, grid_max=3.14159,
    bins=180, periodic=True, gamma=15.0,
)
```

---

## OPES

```python
force = glued.Force(pbc=True, temperature=300.0)
phi = force.add_dihedral([4, 6, 8, 14])

opes = force.add_opes(phi, sigma=0.35, gamma=10.0, pace=500)   # returns the bias index

system.addForce(force)
simulation = app.Simulation(topology, system,
                             mm.LangevinMiddleIntegrator(300, 1.0, 0.002),
                             mm.Platform.getPlatformByName("CUDA"))
simulation.context.setPositions(positions)
simulation.step(10_000_000)

# Diagnostics for this bias (pass the index that add_opes returned)
zed, rct, nker, neff = force.getOPESMetrics(simulation.context, opes)
print(f"OPES: nker={nker:.0f}  neff={neff:.0f}  rct={rct:.3f} kJ/mol")
```

---

## OPES multithermal at constant pressure

This run simulates at 300 K and covers 300 to 450 K. The barostat pressure enters the bias and reweighting.

```python
pressure = 1.0                                   # bar
system.addForce(mm.MonteCarloBarostat(pressure, 300.0))

force = glued.Force(pbc=True, temperature=300.0)
force.add_multithermal(300.0, 450.0, n_temps=12, pace=500, pressure=pressure)
system.addForce(force)

simulation = app.Simulation(topology, system,
                             mm.LangevinMiddleIntegrator(300, 1.0, 0.002),
                             mm.Platform.getPlatformByName("CUDA"))
simulation.context.setPositions(positions)
simulation.step(200_000)                         # observation window, then a first estimate

U, V, volume = [], [], []
for _ in range(20_000):
    simulation.step(500)
    u, v = force.multithermal_uv(simulation.context)
    U.append(u); V.append(v)
    volume.append(simulation.context.getState().getPeriodicBoxVolume())

for T in (300.0, 375.0, 450.0):
    mean_volume, ess = glued.reweight_to_temperature(
        U, V, 300.0, T, observable=volume, pressure=pressure, volume=volume)
    print(f"{T:.0f} K: V = {mean_volume:.2f} nm³, {ess:.0f} effective samples")
```

A small effective sample size at a temperature means the run did not reach it. The range one replica covers shrinks with the square root of the number of atoms.

---

## Bias state checkpoint / restore

```python
# ── Save during a run ────────────────────────────────────────────────────────
simulation.step(5_000_000)

blob = force.getBiasState(simulation.context)
with open("metad_checkpoint.bin", "wb") as fh:
    fh.write(blob)

# Also save the OpenMM state (positions, velocities, box)
simulation.saveState("state.xml")

# ── Resume in a new script ───────────────────────────────────────────────────
force2 = glued.Force(pbc=True, temperature=300.0)
phi2 = force2.add_dihedral([4, 6, 8, 14])
force2.add_metad(phi2, sigma=0.35, height=1.0, pace=500,
                 grid_min=-3.14159, grid_max=3.14159,
                 bins=360, periodic=True, gamma=15.0)
system2.addForce(force2)

simulation2 = app.Simulation(topology, system2, integ, platform)
simulation2.loadState("state.xml")

# The bias state lives in the Context, so restore it after the Simulation exists.
with open("metad_checkpoint.bin", "rb") as fh:
    force2.setBiasState(fh.read(), simulation2.context)

simulation2.step(5_000_000)   # continues from where we left off
```

---

## COLVAR reporter

```python
force = glued.Force(pbc=True, temperature=300.0)
phi = force.add_dihedral([4, 6,  8, 14])
psi = force.add_dihedral([6, 8, 14, 16])
force.add_opes([phi, psi], sigma=0.05, gamma=10.0, pace=500)
system.addForce(force)

simulation = app.Simulation(topology, system, integ, platform)
simulation.context.setPositions(positions)
simulation.reporters.append(
    COLVARReporter('colvar.dat', 100, force, cvNames=['phi', 'psi'])
)
simulation.step(1_000_000)
```

Output file format:
```
#! FIELDS time phi psi
  0.00000    -1.23456     2.34567
  0.20000    -1.19321     2.29810
```

To append to an existing COLVAR file when restarting:
```python
simulation.reporters.append(
    COLVARReporter('colvar.dat', 100, force, append=True)
)
```

---

## H-REUS (Hamiltonian Replica Exchange Umbrella Sampling)

```python
from ReplicaExchange import ReplicaExchange

kT      = glued.GluedForce.kTFromTemperature(300.0)
targets = [-1.8, -1.4, -1.0, -0.6]   # window centres (rad)
replicas = []

for i, target in enumerate(targets):
    sys_i = build_system()   # fresh copy of the OpenMM System each time
    f = glued.Force(pbc=True)
    cv = f.add_dihedral(PHI)
    f.add_harmonic(cv, kappa=30.0, at=target)   # kJ/mol/rad²
    sys_i.addForce(f)
    ctx = mm.Context(sys_i, mm.LangevinMiddleIntegrator(300, 1.0, 0.002),
                     mm.Platform.getPlatformByName("CUDA"))
    ctx.setPositions(start_positions[i])
    replicas.append((ctx, f))

re = ReplicaExchange(replicas, mode="H-REUS", kT=kT, seed=42)
re.run(n_cycles=500, steps_per_cycle=500)   # 500 × 500 = 250 000 MD steps per replica

print(f"Overall acceptance rate: {re.acceptance_rate:.1%}")
for i in range(len(targets) - 1):
    print(f"  pair ({i},{i+1}): {re.pair_acceptance_rate(i, i+1):.1%}")
```

Windows exchange only if they overlap: keep the spacing near `1.4·√(kT/κ)`, which gives an acceptance of about a third (see [ReplicaExchange](python_api.md#h-reus-example)).

---

## T-REMD

```python
from ReplicaExchange import ReplicaExchange

temperatures = [300, 320, 340, 360]   # K
replicas = []

for T in temperatures:
    sys_T = build_system()
    f = glued.Force(pbc=True)
    cv = f.add_dihedral(PHI)
    f.add_abmd(cv, kappa=100.0, to=-1.5)   # optional bias, same definition at all T
    sys_T.addForce(f)
    ctx = mm.Context(sys_T, mm.LangevinMiddleIntegrator(T, 1.0, 0.002),
                     mm.Platform.getPlatformByName("CUDA"))
    ctx.setPositions(start_positions)
    replicas.append((ctx, f))

re = ReplicaExchange(replicas, mode="T-REMD", temperatures=temperatures, seed=99)
re.run(n_cycles=500, steps_per_cycle=1000)
```

The exchange test uses each replica's complete potential energy, including the bias, so the bias needs no force group of its own. `run` steps the replicas one after another.

---

## Multi-walker Metadynamics

Two walkers deposit into one MetaD bias. The pool merges their hills every `sync_interval` steps (here, after every deposit); step the walkers only through the pool.

```python
def make_walker(system):
    f = glued.Force(pbc=True, temperature=300.0)
    cv = f.add_dihedral(PHI)
    f.add_metad(cv, sigma=0.35, height=1.0, pace=500,
                grid_min=-3.14159, grid_max=3.14159,
                bins=360, periodic=True, gamma=15.0)
    system.addForce(f)
    ctx = mm.Context(system, mm.LangevinMiddleIntegrator(300, 1, 0.002), platform)
    return ctx, f

ctx0, f0 = make_walker(build_system())
ctx1, f1 = make_walker(build_system())
ctx0.setPositions(start_positions)
ctx1.setPositions(start_positions)

from MultiGPUManager import MultiWalkerPool
pool = MultiWalkerPool([[ctx0, ctx1]], [[f0, f1]], bias_index=0, sync_interval=500)
pool.run(10000)
pool.close()
```

---

## Applying a precomputed external bias

Load a 1-D free-energy profile (for example from a separate calculation) and apply its negative as a bias to flatten it. The grid holds the bias energy itself: `+pmf` would make the wells twice as deep.

```python
import numpy as np

data    = np.loadtxt("pmf_phi.dat")   # columns: [phi_rad, pmf_kJmol]
phi_vals = data[:, 0]
pmf      = data[:, 1]

force = glued.Force(pbc=True)
phi = force.add_dihedral(PHI)

origin  = float(phi_vals[0])
maximum = float(phi_vals[-1])
n_bins  = len(pmf) - 1   # non-periodic: actualPoints = numBins + 1

force.addBias(
    glued.GluedForce.BIAS_EXTERNAL,
    [phi],
    [origin, maximum] + list(-pmf),   # origin, max, then grid values (kJ/mol)
    [n_bins, 0]                        # numBins, isPeriodic=False
)
```

---

## Expression CV

Combine existing CVs algebraically with the Lepton parser.

```python
force = glued.Force(pbc=True)

d_oh = force.add_distance([O, H])
d_nh = force.add_distance([N, H])

# Proton transfer coordinate: d(O-H) - d(N-H)
pt = force.add_expression("cv0 - cv1", [d_oh, d_nh])

force.add_harmonic(pt, kappa=500.0, at=0.0)
```

---

## XML serialization round-trip

```python
# Build and run
system = build_system_with_glued_force()
# ... simulation ...

# Serialize
xml = mm.XmlSerializer.serialize(system)
with open("system.xml", "w") as fh:
    fh.write(xml)

# Deserialize
with open("system.xml") as fh:
    system2 = mm.XmlSerializer.deserialize(fh.read())

# Recover GluedForce from the deserialized system
import gluedplugin as gp
force2 = None
for i in range(system2.getNumForces()):
    f = gp.GluedForce.cast(system2.getForce(i))
    if f is not None:
        force2 = f
        break

# Restore bias state separately (grid data is not in the XML). The state
# lives in a Context, so create one from the deserialized System first.
context2 = mm.Context(system2, mm.LangevinMiddleIntegrator(300, 1.0, 0.002),
                      mm.Platform.getPlatformByName("CUDA"))
with open("bias.bin", "rb") as fh:
    force2.setBiasState(fh.read(), context2)
```
