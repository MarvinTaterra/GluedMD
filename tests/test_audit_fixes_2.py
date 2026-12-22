"""
Regression tests for the second correctness audit (21 December 2026).

Each test pins one defect that was fixed:

* energy minimisation from a structure with a clash (OpenMM then repeats the force
  evaluation on the CPU platform)
* extended Lagrangian: no energy drift
* MaxEnt with an error model: multiplier stays inside the limit, inequality types
* energy CV after updateParametersInContext()
* a NaN coordinate neither crashes nor damages the bias
* centre-of-mass distance and gyration of large groups far from the origin
* angles close to 0 and pi
* coordination: large groups, overlapping groups, coincident atoms
* multithermal: unbiased observation window, unrelaxed start, pressure
* checkpoints: version 2 still loads, counters beyond 32 bits, rewinding by one step,
  no NaN grid, glued.reinitialize()
* copying, pickling and casting a GluedForce
* input checks and unit conversion in the Python API

Periodic CVs, the minimum image in tilted boxes and the force of every CV are covered
in test_force_consistency.py, walker pools and replica exchange in
test_walker_pool_and_exchange.py, the convergence reporter in its own file.
"""
import copy
import gc
import math
import pickle
import struct

import numpy as np
import pytest
import openmm as mm
from openmm import unit

import glued
import gluedplugin as gp
from MultiGPUManager import BiasStateMerger

GF = gp.GluedForce
KJ = unit.kilojoule_per_mole
KJNM = unit.kilojoule_per_mole / unit.nanometer
KT = GF.kTFromTemperature(300.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _context(force, positions, platform, *, masses=12.0, box=None, integrator=None,
             precision="double", extra_forces=(), velocities=None):
    system = mm.System()
    for i in range(len(positions)):
        system.addParticle(float(masses if np.isscalar(masses) else masses[i]))
    if box is not None:
        system.setDefaultPeriodicBoxVectors([box, 0, 0], [0, box, 0], [0, 0, box])
    for extra in extra_forces:
        system.addForce(extra)
    if force is not None:
        system.addForce(force)
    context = mm.Context(system, integrator or mm.VerletIntegrator(0.001), platform,
                         {"Precision": precision})
    context.setPositions(np.asarray(positions, dtype=float))
    if velocities is not None:
        context.setVelocities(np.asarray(velocities, dtype=float))
    return context


def _energy(context):
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)


def _forces(context):
    return context.getState(getForces=True).getForces(asNumpy=True).value_in_unit(KJNM)


def _cv(force, context, index=0):
    context.getState(getEnergy=True)
    return force.getLastCVValues(context)[index]


def _state(force, context):
    return BiasStateMerger.parse(force.getBiasState(context), force)


def _doubles(data):
    return np.frombuffer(data, dtype="<f8")


def _lennard_jones(n_side=5, box=2.4, epsilon=0.8):
    """Cubic lattice of LJ particles; returns (force, positions)."""
    force = mm.NonbondedForce()
    force.setNonbondedMethod(force.CutoffPeriodic)
    force.setCutoffDistance(0.9)
    for _ in range(n_side ** 3):
        force.addParticle(0.0, 0.32, epsilon)
    grid = (np.arange(n_side) + 0.5) * box / n_side
    positions = np.array([[x, y, z] for x in grid for y in grid for z in grid])
    return force, positions


# ---------------------------------------------------------------------------
# Minimisation: the CPU fallback of OpenMM's LocalEnergyMinimizer
# ---------------------------------------------------------------------------

def _clash(add_bias, platform):
    lj, positions = _lennard_jones()
    positions[1] = positions[0] + [0.0, 0.0, 0.12]     # force far beyond the fixed-point range
    force = None
    if add_bias is not None:
        force = glued.Force(pbc=True, temperature=300.0)
        add_bias(force)
    context = _context(force, positions, platform, masses=40.0, box=2.4,
                       precision="mixed", extra_forces=[lj])
    return force, context


@pytest.mark.parametrize("bias", ["harmonic", "opes", "energy_cv", "multithermal"])
def test_minimise_structure_with_a_clash(platform, bias):
    adders = {
        "harmonic": lambda f: f.add_harmonic(f.add_distance([0, 60]), 5000.0, 0.8),
        "opes": lambda f: f.add_opes(f.add_distance([0, 60]), sigma=0.05),
        "energy_cv": lambda f: f.add_linear(f.add_energy_cv(), 0.5),
        "multithermal": lambda f: f.add_multithermal(300.0, 400.0, 4),
    }
    force, context = _clash(adders[bias], platform)
    before = _energy(context)
    mm.LocalEnergyMinimizer.minimize(context)
    after = _energy(context)
    assert before > 1e4 and after < -100.0
    # With maxIterations=0 the gradient norm must be below the default tolerance.
    assert np.sqrt((_forces(context) ** 2).mean()) < 15.0
    if bias == "harmonic":
        assert _cv(force, context) == pytest.approx(0.8, abs=0.02)


def test_plain_cpu_context_is_refused_with_a_reason():
    for name in ("CPU", "Reference"):
        force = glued.Force()
        force.add_harmonic(force.add_distance([0, 1]), 100.0, 0.2)
        system = mm.System()
        system.addParticle(1.0)
        system.addParticle(1.0)
        system.addForce(force)
        with pytest.raises(mm.OpenMMException, match="CUDA and OpenCL"):
            mm.Context(system, mm.VerletIntegrator(0.001),
                       mm.Platform.getPlatformByName(name))


# ---------------------------------------------------------------------------
# Extended Lagrangian
# ---------------------------------------------------------------------------

def test_extended_lagrangian_conserves_energy(platform):
    """Atoms plus auxiliary particle at constant energy, documented kappa and mass, 2 fs.

    The energy of the atoms and the coupling oscillates by a few kJ/mol while the
    auxiliary particle exchanges energy with them. It used to grow by e every 15 ps.
    """
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, 0.3, 2000.0)
    force = glued.Force(temperature=300.0)
    force.addBias(GF.BIAS_EXT_LAGRANGIAN, [force.add_distance([0, 1])], [5000.0, 50.0], [])
    context = _context(force, [[0, 0, 0], [0.33, 0, 0]], platform,
                       integrator=mm.VerletIntegrator(0.002), extra_forces=[bond],
                       velocities=[[-0.1, 0, 0], [0.1, 0, 0]])

    def highest(samples):
        top = 0.0
        for _ in range(samples):
            context.getIntegrator().step(7)
            state = context.getState(getEnergy=True)
            top = max(top, (state.getPotentialEnergy() + state.getKineticEnergy())
                      .value_in_unit(KJ))
        return top

    start = highest(500)
    context.getIntegrator().step(30000)          # 60 ps
    assert highest(500) < 1.1 * start


# ---------------------------------------------------------------------------
# MaxEnt error models
# ---------------------------------------------------------------------------

def _maxent_lambda(platform, x, target, *, sigma, alpha=1.0, kappa, restraint, error, updates):
    """Multiplier after ``updates`` updates on a particle that stays at x."""
    force = glued.Force(temperature=300.0)
    cv = force.add_position(0, 0)
    force.addBias(GF.BIAS_MAXENT, [cv], [KT, sigma, alpha, target, kappa, 1e9],
                  [1, restraint, error])
    context = _context(force, [[x, 0, 0], [0, 1, 0]], platform, masses=[0.0, 1.0])
    history = []
    for _ in range(updates):
        context.getIntegrator().step(1)
        history.append(_doubles(_state(force, context)["maxent"][0])[0])
    return history


@pytest.mark.parametrize("error", [0, 1])
@pytest.mark.parametrize("restraint", [0, 1, 2])
def test_maxent_update_rule(platform, restraint, error):
    """Replay of PLUMED's update: noise term from the applied multiplier, clamp afterwards."""
    x, target, sigma, kappa = 0.4, 0.1, 0.5, 3.0
    if restraint == 2:
        x, target = target, x
    got = _maxent_lambda(platform, x, target, sigma=sigma, kappa=kappa, restraint=restraint,
                         error=error, updates=25)
    pole = math.sqrt(2.0) / sigma
    lam, expected = 0.0, []
    for _ in got:
        applied = {0: lam, 1: min(lam, 0.0), 2: max(lam, 0.0)}[restraint]
        xi = -applied * sigma ** 2
        if error == 1:
            xi /= 1.0 - applied ** 2 / pole ** 2
        lam += kappa * (x + xi - target)
        if error == 1:
            lam = min(max(lam, -(pole - 0.01)), pole - 0.01)
        expected.append(lam)
    # tau is finite (1e9), so the learning rate decays by parts in 1e9.
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_maxent_laplace_multiplier_stays_below_the_pole(platform):
    """A target that needs a multiplier beyond the pole used to make it diverge."""
    got = _maxent_lambda(platform, 0.9, 0.0, sigma=0.3, kappa=10.0, restraint=0, error=1,
                         updates=60)
    limit = math.sqrt(2.0) / 0.3
    assert np.max(np.abs(got)) < limit


# ---------------------------------------------------------------------------
# Energy CV
# ---------------------------------------------------------------------------

def test_energy_cv_follows_changed_parameters(platform):
    lj, positions = _lennard_jones()
    force = glued.Force(pbc=True, temperature=300.0)
    cv = force.add_energy_cv()
    force.add_linear(cv, 0.0)
    context = _context(force, positions, platform, masses=40.0, box=2.4, extra_forces=[lj])
    assert _cv(force, context, cv) == pytest.approx(_energy(context), rel=1e-6)

    for i in range(lj.getNumParticles()):
        lj.setParticleParameters(i, 0.0, 0.32, 1.6)
    lj.updateParametersInContext(context)
    force.refreshEnergyCV(context)
    assert _cv(force, context, cv) == pytest.approx(_energy(context), rel=1e-6)


def test_refresh_energy_cv_keeps_the_bias(platform):
    lj, positions = _lennard_jones()
    force = glued.Force(pbc=True, temperature=300.0)
    force.add_multithermal(300.0, 400.0, 4, pace=5, observation_steps=10)
    context = _context(force, positions, platform, masses=40.0, box=2.4, extra_forces=[lj],
                       integrator=mm.LangevinMiddleIntegrator(300, 1, 0.002))
    context.getIntegrator().step(100)
    before = force.getBiasState(context), _energy(context)
    force.refreshEnergyCV(context)
    assert force.getBiasState(context) == before[0]
    assert _energy(context) == pytest.approx(before[1], rel=1e-6)


def test_refresh_energy_cv_needs_an_energy_cv(platform):
    force = glued.Force()
    force.add_distance([0, 1])
    context = _context(force, [[0, 0, 0], [0.3, 0, 0]], platform)
    with pytest.raises(RuntimeError, match="no energy CV"):
        force.refreshEnergyCV(context)


# ---------------------------------------------------------------------------
# NaN coordinates
# ---------------------------------------------------------------------------

def _nan_case(force, cv, kind):
    if kind == "metad":
        force.add_metad(cv, 0.1, 1.0, 1, grid_min=-1.0, grid_max=1.0, bins=50)
    elif kind == "pbmetad":
        force.addBias(GF.BIAS_PBMETAD, [cv], [1.0, 5.0, KT, 0.1, -1.0, 1.0],
                      [1, 50, 0])
    elif kind == "external":
        force.addBias(GF.BIAS_EXTERNAL, [cv], [-1.0, 1.0] + [0.1 * i for i in range(11)],
                      [10, 0])
    elif kind == "opes":
        force.add_opes(cv, sigma=0.1, pace=1)
    elif kind == "opes_adaptive":
        force.add_opes(cv, pace=1, adaptive_sigma_stride=2, sigma_min=0.01)
    elif kind == "eds":
        force.add_eds(cv, 0.1, pace=2)


@pytest.mark.parametrize("kind", ["metad", "pbmetad", "external", "opes", "opes_adaptive", "eds"])
def test_nan_coordinate_is_reported_and_leaves_the_bias_alone(platform, kind):
    """A NaN used to index a grid out of bounds, which killed the CUDA context and Python."""
    force = glued.Force(temperature=300.0)
    _nan_case(force, force.add_position(0, 0), kind)
    good = [[0.2, 0, 0], [0, 1, 0]]
    context = _context(force, good, platform, integrator=mm.VerletIntegrator(1e-5),
                       velocities=[[5.0, 0, 0], [0, 0, 0]])
    context.getIntegrator().step(6)
    before, energy = force.getBiasState(context), _energy(context)
    position = context.getState(getPositions=True).getPositions(asNumpy=True)

    context.setPositions([[math.nan, 0, 0], [0, 1, 0]])
    assert math.isnan(_energy(context))
    try:
        context.getIntegrator().step(1)       # would deposit; OpenMM itself may object
    except mm.OpenMMException:
        pass
    after = force.getBiasState(context)
    context.setPositions(position)
    context.setVelocities([[0, 0, 0], [0, 0, 0]])
    assert np.isfinite(_doubles(after[24:24 + 8 * ((len(after) - 24) // 8)])).any()
    force.setBiasState(before, context)
    assert _energy(context) == pytest.approx(energy, rel=1e-9)
    # The history itself has not taken up the NaN: the state still loads (nonfinite values
    # are rejected on loading).
    force.setBiasState(after, context)


# ---------------------------------------------------------------------------
# Group CVs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shift", [0.0, 100.0])
def test_large_group_com_and_gyration(platform, shift):
    rng = np.random.default_rng(3)
    n = 20000
    positions = rng.random((n, 3)) * 6.0 + shift
    masses = rng.choice([1.008, 12.011, 14.007, 15.999], n)
    half = n // 2
    force = glued.Force(pbc=False)
    force.add_com_distance(range(half), range(half, n))
    force.add_gyration(range(n))
    context = _context(force, positions, platform, masses=masses)
    a, b = (np.average(positions[s], axis=0, weights=masses[s])
            for s in (slice(0, half), slice(half, n)))
    centre = np.average(positions, axis=0, weights=masses)
    rg = math.sqrt(np.average(((positions - centre) ** 2).sum(1), weights=masses))
    assert _cv(force, context, 0) == pytest.approx(np.linalg.norm(a - b), abs=1e-9)
    assert _cv(force, context, 1) == pytest.approx(rg, abs=1e-9)


@pytest.mark.parametrize("kind", ["com", "gyration"])
def test_group_cvs_of_every_size_at_once(platform, kind):
    """The atoms of a group CV are shared by up to 128 threads: sizes around that number,
    and more CVs than a GPU runs thread blocks, must give every value and gradient."""
    rng = np.random.default_rng(6)
    x = rng.uniform(0.0, 3.0, (900, 3))
    masses = rng.uniform(1.0, 30.0, len(x))
    sizes = [2, 3, 127, 128, 129, 300] + [5] * 500
    slopes = rng.uniform(-3.0, 3.0, len(sizes))

    force = glued.Force()
    values, expected = [], np.zeros_like(x)
    for size, slope in zip(sizes, slopes):
        atoms = rng.permutation(len(x))
        a, b = atoms[:size], atoms[size:2 * size + 1]
        wa, wb = masses[a] / masses[a].sum(), masses[b] / masses[b].sum()
        if kind == "com":
            cv = force.add_com_distance(a.tolist(), b.tolist())
            d = wb @ x[b] - wa @ x[a]
            value = np.linalg.norm(d)
            np.add.at(expected, a, slope * wa[:, None] * d / value)
            np.add.at(expected, b, -slope * wb[:, None] * d / value)
        else:
            cv = force.add_gyration(a.tolist())
            d = x[a] - wa @ x[a]
            value = math.sqrt(wa @ (d ** 2).sum(axis=1))
            np.add.at(expected, a, -slope * wa[:, None] * d / value)
        values.append(value)
        force.add_linear([cv], [slope])

    context = _context(force, x, platform, masses=masses)
    np.testing.assert_allclose(_forces(context), expected, atol=1e-5)
    np.testing.assert_allclose(force.getLastCVValues(context), values, rtol=1e-12)


@pytest.mark.parametrize("precision", ["mixed", "double"])
@pytest.mark.parametrize("delta", [1e-3, 3e-3, 1e-2])
@pytest.mark.parametrize("near", [0.0, math.pi])
def test_angle_gradient_near_collinear(platform, near, delta, precision):
    """|d(theta)/dr_A| = 1/|r_AB| exactly, also next to theta = 0 and pi."""
    theta = abs(near - delta)
    a, b, c = [0.11, 0, 0], [0, 0, 0], [0.13 * math.cos(theta), 0.13 * math.sin(theta), 0]
    force = glued.Force()
    force.add_linear(force.add_angle([0, 1, 2]), 1000.0)
    context = _context(force, [a, b, c], platform, precision=precision)
    tolerance = 1e-6 if precision == "double" else 1e-4      # gradients are stored as float
    assert _cv(force, context) == pytest.approx(theta, abs=1e-6 if precision == "mixed" else 1e-9)
    forces = _forces(context)
    assert forces[0][1] == pytest.approx(1000.0 / 0.11, rel=tolerance)
    assert np.linalg.norm(forces[2]) == pytest.approx(1000.0 / 0.13, rel=tolerance)


# ---------------------------------------------------------------------------
# Coordination number
# ---------------------------------------------------------------------------

def _coordination(positions, group_a, group_b, r0, n=6, m=12):
    """Value and gradient, straight from the definition."""
    value, gradient = 0.0, np.zeros_like(positions)
    for i in group_a:
        others = np.array([j for j in group_b if j != i])
        d = positions[i] - positions[others]
        r = np.linalg.norm(d, axis=1)
        x = r / r0
        value += ((1 - x ** n) / (1 - x ** m)).sum()
        slope = ((-n * x ** (n - 1) * (1 - x ** m) + m * x ** (m - 1) * (1 - x ** n))
                 / (1 - x ** m) ** 2 / r0)
        pull = (slope / r)[:, None] * d
        gradient[i] += pull.sum(0)
        np.add.at(gradient, others, -pull)
    return value, gradient


@pytest.mark.parametrize("sizes", [(1, 600), (600, 1), (300, 400)])
def test_coordination_of_large_groups(platform, sizes):
    rng = np.random.default_rng(5)
    positions = rng.random((sum(sizes) + 20, 3)) * 3.0
    order = rng.permutation(len(positions))
    a, b = order[:sizes[0]], order[sizes[0]:sum(sizes)]
    force = glued.Force()
    force.add_linear(force.add_coordination(a, b, 0.4), 1.0)
    context = _context(force, positions, platform)
    value, gradient = _coordination(positions, a, b, 0.4)
    assert _cv(force, context) == pytest.approx(value, rel=1e-10)
    np.testing.assert_allclose(_forces(context), -gradient, atol=1e-5, rtol=1e-5)


def test_coordination_two_cvs_with_overlapping_groups(platform):
    """An atom in both groups is not paired with itself; two CVs do not mix."""
    rng = np.random.default_rng(6)
    positions = rng.random((40, 3))
    groups = [(list(range(25)), list(range(10, 40))), (list(range(30, 40)), list(range(5)))]
    force = glued.Force()
    for (a, b), k in zip(groups, (1.0, -2.0)):
        force.add_linear(force.add_coordination(a, b, 0.3, 8, 14), k)
    context = _context(force, positions, platform)
    parts = [_coordination(positions, a, b, 0.3, 8, 14) for a, b in groups]
    context.getState(getEnergy=True)
    np.testing.assert_allclose(force.getLastCVValues(context), [p[0] for p in parts], rtol=1e-10)
    np.testing.assert_allclose(_forces(context), -parts[0][1] + 2.0 * parts[1][1],
                               atol=1e-4, rtol=1e-5)


def test_coordination_of_coincident_atoms(platform):
    """f(0) = 1, for different atoms at one position as for any other pair."""
    force = glued.Force()
    force.add_linear(force.add_coordination([0], [1, 2], 0.3), 1.0)
    context = _context(force, [[0.1, 0.2, 0.3]] * 2 + [[5.0, 0, 0]], platform)
    assert _cv(force, context) == pytest.approx(1.0, abs=1e-6)
    assert np.isfinite(_forces(context)).all()


# ---------------------------------------------------------------------------
# Multithermal
# ---------------------------------------------------------------------------

def _oscillators(platform, start, *, pace=10, seed=1, **options):
    """100 particles in harmonic wells; <U> = 1.5 kT per particle."""
    well = mm.CustomExternalForce("500*(x*x+y*y+z*z)")
    n = 100
    for i in range(n):
        well.addParticle(i, [])
    force = glued.Force(temperature=300.0)
    force.add_multithermal(300.0, 500.0, 6, pace=pace, **options)
    integrator = mm.LangevinMiddleIntegrator(300.0, 5.0, 0.004)
    integrator.setRandomNumberSeed(seed)
    context = _context(force, np.full((n, 3), start), platform, integrator=integrator,
                       extra_forces=[well])
    context.setVelocitiesToTemperature(300.0, seed)
    return force, context


def _delta_f(force, context):
    delta_f, _, counter, _ = _state(force, context)["multithermal"][0]
    return _doubles(delta_f), counter


def test_multithermal_observation_window(platform):
    """No bias during the window, then DeltaF_l = kT0 (beta_l - beta0) <U>.

    The window counts updates (every ``pace`` steps), here every second step."""
    _, context = _oscillators(platform, 0.05, observation_steps=1000, pace=1000)
    context.getIntegrator().step(2000)          # equilibrate without a bias
    force2, context2 = _oscillators(platform, 0.05, observation_steps=40, pace=2, seed=2)
    context2.setPositions(context.getState(getPositions=True).getPositions())
    energies = []
    for update in range(1, 400):
        energies.append(_cv(force2, context2))
        assert force2.getLastBias(context2) == 0.0
        context2.getIntegrator().step(1)
        delta_f, counter = _delta_f(force2, context2)
        if counter > 0:
            break
        context2.getIntegrator().step(1)
    assert update >= 40 and update % 10 == 0
    mean = np.mean(energies[-20:])              # the last two of the blocks of 10
    betas = np.array([1.0 / GF.kTFromTemperature(t) for t in force2._multithermal['temps']])
    np.testing.assert_allclose(delta_f, KT * (betas - 1.0 / KT) * mean, rtol=1e-6)
    _energy(context2)
    assert force2.getLastBias(context2) != 0.0


def test_multithermal_waits_for_a_drifting_energy(platform):
    """From a structure at the energy minimum U climbs to 1.5 kT per particle; offsets
    taken from the start would tie the system to low energies."""
    force, context = _oscillators(platform, 0.0, observation_steps=40, pace=2)
    context.setVelocities(np.zeros((100, 3)))
    betas = np.array([1.0 / GF.kTFromTemperature(t) for t in force._multithermal['temps']])
    for _ in range(2000):
        context.getIntegrator().step(1)
        delta_f, counter = _delta_f(force, context)
        if counter > 0:
            break
    reference = delta_f[-1] / (KT * (betas[-1] - 1.0 / KT))
    assert reference == pytest.approx(100 * 1.5 * KT, rel=0.25)


def test_multithermal_short_window_is_the_plain_mean(platform):
    force, context = _oscillators(platform, 0.05, observation_steps=1, pace=1000)
    first = _cv(force, context)
    context.getIntegrator().step(1)
    delta_f, counter = _delta_f(force, context)
    betas = np.array([1.0 / GF.kTFromTemperature(t) for t in force._multithermal['temps']])
    assert counter == 1
    np.testing.assert_allclose(delta_f, KT * (betas - 1.0 / KT) * first, rtol=1e-6)


def test_multithermal_with_pressure_acts_on_the_enthalpy(platform):
    """V_bias(U, vol) with pressure p equals V_bias(U + p vol) without."""
    pressure = 2000.0
    lj, positions = _lennard_jones()
    # Off the lattice sites, where the physical force vanishes.
    positions = positions + np.random.default_rng(2).normal(0.0, 0.01, positions.shape)
    values = []
    for given in (None, pressure):
        force = glued.Force(pbc=True, temperature=300.0)
        force.add_multithermal(300.0, 500.0, 5, pace=5, observation_steps=1, pressure=given)
        context = _context(force, positions, platform, masses=40.0, box=2.4,
                           extra_forces=[copy.copy(lj)])
        state = _state(force, context)
        betas = np.array([1.0 / GF.kTFromTemperature(t) for t in force._multithermal['temps']])
        offsets = KT * (betas - 1.0 / KT) * (-300.0)
        unbiased = _forces(context)
        state["multithermal"] = [(offsets.tobytes(), 0.0, 1.0, bytes(48))]
        force.setBiasState(BiasStateMerger.pack(state), context)
        u, v = force.multithermal_uv(context)
        h = u + (0.0 if given is None else pressure * 0.0602214076 * 2.4 ** 3)
        diff = -(betas - 1.0 / KT) * h + offsets / KT
        assert v == pytest.approx(-KT * np.log(np.mean(np.exp(diff))), rel=1e-9)
        # The bias scales the physical force by dV/dU.
        weights = np.exp(diff - diff.max())
        slope = KT * np.sum(weights * (betas - 1.0 / KT)) / np.sum(weights)
        added = _forces(context) - unbiased
        assert np.sum(added * unbiased) / np.sum(unbiased ** 2) == pytest.approx(slope, rel=1e-3)
        np.testing.assert_allclose(added, slope * unbiased, rtol=0,
                                   atol=1e-3 * np.abs(slope * unbiased).max())
        values.append(v)
    assert abs(values[0] - values[1]) > 0.1


def test_multithermal_reweighting_at_constant_pressure():
    """An ideal gas of N particles: reweighting its volume needs the p*V term.

    p(V) ~ V^N exp(-beta p V), so <V>_T = (N+1) kT / p.
    """
    rng = np.random.default_rng(0)
    n, pressure, t0, t1 = 20, 1000.0, 300.0, 320.0
    p = pressure * 0.0602214076
    volume = rng.gamma(n + 1, GF.kTFromTemperature(t0) / p, 400000)
    zero = np.zeros_like(volume)
    mean, _ = glued.reweight_to_temperature(zero, zero, t0, t1, volume,
                                            pressure=pressure, volume=volume)
    assert mean == pytest.approx((n + 1) * GF.kTFromTemperature(t1) / p, rel=2e-3)
    with_units = glued.multithermal_log_weights(
        zero, zero, t0, t1, pressure=pressure * unit.bar, volume=volume * unit.nanometer ** 3)
    np.testing.assert_allclose(
        with_units, glued.multithermal_log_weights(zero, zero, t0, t1, pressure=pressure,
                                                   volume=volume))
    # Collected frame by frame, the volumes are a list of Quantities.
    few = [v * unit.nanometer ** 3 for v in volume[:5]]
    np.testing.assert_allclose(
        glued.multithermal_log_weights(zero[:5], zero[:5], t0, t1, pressure=pressure, volume=few),
        with_units[:5])
    with pytest.raises(ValueError, match="together"):
        glued.multithermal_log_weights(zero, zero, t0, t1, pressure=1.0)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def _all_history_biases(platform, seed=4):
    force = glued.Force(temperature=300.0)
    x, y = force.add_position(0, 0), force.add_position(0, 1)
    energy = force.add_energy_cv()
    force.add_opes(x, sigma=0.05, pace=3)
    force.add_abmd(y, 10.0, 1.0)
    force.add_metad([x, y], 0.1, 0.5, 4, grid_min=-2.0, grid_max=2.0, bins=40, gamma=8.0)
    force.addBias(GF.BIAS_PBMETAD, [x, y],
                  [0.5, 5.0, KT, 0.1, -2.0, 2.0, 0.1, -2.0, 2.0], [5, 40, 0, 40, 0])
    force.addBias(GF.BIAS_OPES_EXPANDED, [x], [KT, 1.0], [2])
    force.addBias(GF.BIAS_EXT_LAGRANGIAN, [y], [100.0, 10.0], [])
    force.add_eds(x, 0.1, pace=4)
    force.addBias(GF.BIAS_MAXENT, [y], [KT, 0.0, 1.0, 0.1, 0.5, 100.0], [6, 0, 0])
    force.addBias(GF.BIAS_OPES_MULTITHERMAL, [energy], [KT, 1 / KT, 0.8 / KT], [7, 1])
    well = mm.CustomExternalForce("50*(x*x+y*y+z*z)")
    well.addParticle(0, [])
    integrator = mm.LangevinMiddleIntegrator(300.0, 5.0, 0.004)
    integrator.setRandomNumberSeed(seed)
    context = _context(force, [[0.1, 0.05, 0]], platform, integrator=integrator,
                       extra_forces=[well])
    return force, context


def _as_version_2(state):
    """The layout written before this audit: 32-bit counters, no observation block."""
    out = bytearray(b"GPUS" + struct.pack("<iQq", 2, state["config_hash"], state["last_update"]))

    def count(entries):
        out.extend(struct.pack("<i", len(entries)))

    count(state["opes"])
    for k, sum_uprob, samples, deposits, weights, *arrays in state["opes"]:
        out.extend(struct.pack("<idiid", k, sum_uprob, samples, deposits, weights))
        out.extend(b"".join(arrays))
    count(state["abmd"])
    out.extend(b"".join(state["abmd"]))
    count(state["metad"])
    for deposits, grid in state["metad"]:
        out.extend(struct.pack("<i", deposits) + grid)
    count(state["pbmetad"])
    for sub_grids in state["pbmetad"]:
        count(sub_grids)
        for deposits, grid in sub_grids:
            out.extend(struct.pack("<i", deposits) + grid)
    out.extend(struct.pack("<iii", state["n_external"], state["n_linear"], state["n_wall"]))
    count(state["opes_expanded"])
    for log_z, updates in state["opes_expanded"]:
        out.extend(struct.pack("<di", log_z, updates))
    count(state["ext_lag"])
    for initialized, s, p in state["ext_lag"]:
        out.extend(struct.pack("<i", initialized) + s + p)
    count(state["eds"])
    for sections in state["eds"]:
        out.extend(b"".join(sections))
    count(state["maxent"])
    out.extend(b"".join(state["maxent"]))
    count(state["multithermal"])
    for delta_f, rct, counter, _ in state["multithermal"]:
        out.extend(struct.pack("<i", len(delta_f) // 8) + delta_f)
        out.extend(struct.pack("<dd", rct, counter))
    return bytes(out)


def test_version_2_checkpoint_loads(platform):
    force, context = _all_history_biases(platform)
    context.getIntegrator().step(50)
    blob, energy = force.getBiasState(context), _energy(context)
    state = BiasStateMerger.parse(blob, force)
    assert all(len(state[s]) == 1 for s in ("opes", "abmd", "metad", "pbmetad", "opes_expanded",
                                            "ext_lag", "eds", "maxent", "multithermal"))
    assert state["multithermal"][0][2] > 1      # initialised, so nothing is lost with the window
    assert BiasStateMerger.pack(state) == blob
    old = _as_version_2(state)
    assert len(old) < len(blob)

    fresh_force, fresh = _all_history_biases(platform)
    fresh.setPositions(context.getState(getPositions=True).getPositions())
    assert _energy(fresh) != pytest.approx(energy, rel=1e-6)
    fresh_force.setBiasState(old, fresh)
    assert _energy(fresh) == pytest.approx(energy, rel=1e-12)
    # Loaded and written again, and converted in Python: the same version-3 state.
    # (The observation block is zero in both; it is not used any more at this point.)
    assert fresh_force.getBiasState(fresh) == BiasStateMerger.pack(
        BiasStateMerger.parse(old, force))


@pytest.mark.parametrize("version", [1, 4])
def test_other_checkpoint_versions_are_refused(platform, version):
    force, context = _all_history_biases(platform)
    blob = bytearray(force.getBiasState(context))
    struct.pack_into("<i", blob, 4, version)
    with pytest.raises(Exception, match=f"version {version}"):
        force.setBiasState(bytes(blob), context)
    with pytest.raises(ValueError, match=f"version {version}"):
        BiasStateMerger.parse(bytes(blob), force)


def test_counters_beyond_32_bits(platform):
    """Bias histories used to stop, or overflow, at 2^31 counts."""
    force, context = _all_history_biases(platform)
    context.getIntegrator().step(20)
    state = _state(force, context)
    big = 2 ** 31 + 5
    # The OPES deposit counter starts at 1, getNumOPESDeposits() at 0.
    k, uprob, _, _, *rest = state["opes"][0]
    state["opes"][0] = (k, uprob, big, big, *rest)
    state["metad"][0] = (big, state["metad"][0][1])
    state["opes_expanded"][0] = (state["opes_expanded"][0][0], big)
    force.setBiasState(BiasStateMerger.pack(state), context)
    context.getIntegrator().step(12)
    after = _state(force, context)
    assert after["opes"][0][2:4] == (big + 4, big + 4)
    assert after["metad"][0][0] == big + 3
    assert after["opes_expanded"][0][1] == big + 6
    assert force.getNumOPESDeposits(context, 0) == big + 3


def test_rewind_by_one_step_repeats_the_update(platform):
    """Going back one step and repeating it must commit the bias update again."""
    force = glued.Force(temperature=300.0)
    force.add_metad(force.add_position(0, 0), 0.1, 1.0, 1, grid_min=-1.0, grid_max=1.0)
    context = _context(force, [[0.2, 0, 0]], platform)
    integrator = context.getIntegrator()
    integrator.step(5)
    checkpoint, blob = context.createCheckpoint(), force.getBiasState(context)
    integrator.step(1)
    expected = force.getBiasState(context)
    context.loadCheckpoint(checkpoint)
    force.setBiasState(blob, context)
    integrator.step(1)
    assert force.getBiasState(context) == expected


@pytest.mark.parametrize("section", ["metad", "pbmetad", "abmd", "eds", "maxent"])
def test_nonfinite_checkpoint_is_rejected_and_rolled_back(platform, section):
    force, context = _all_history_biases(platform)
    context.getIntegrator().step(20)
    before = force.getBiasState(context)
    state = BiasStateMerger.parse(before, force)
    entry = state[section][0]
    nan = struct.pack("<d", math.nan)
    if section == "metad":
        state[section][0] = (entry[0], nan + entry[1][8:])
    elif section == "pbmetad":
        state[section][0] = [(entry[0][0], nan + entry[0][1][8:])] + entry[1:]
    elif section == "eds":
        state[section][0] = (nan + entry[0][8:], *entry[1:])
    else:
        state[section][0] = nan + entry[8:]
    with pytest.raises(Exception, match="nonfinite"):
        force.setBiasState(BiasStateMerger.pack(state), context)
    assert force.getBiasState(context) == before


def test_reinitialize_keeps_the_bias(platform):
    """context.reinitialize(preserveState=True) alone starts with an empty bias."""
    force, context = _all_history_biases(platform)
    context.getIntegrator().step(30)
    blob, energy = force.getBiasState(context), _energy(context)
    glued.reinitialize(context)
    assert force.getBiasState(context) == blob
    assert _energy(context) == pytest.approx(energy, rel=1e-9)
    context.reinitialize(preserveState=True)
    assert force.getBiasState(context) != blob


def test_failed_context_creation_leaves_no_trace(platform):
    """The force stays bound to exactly one Context after a second one failed."""
    force = glued.Force(temperature=300.0)
    cv = force.add_position(0, 0)
    force.add_harmonic(cv, 10.0, 0.0)
    context = _context(force, [[0.1, 0, 0]], platform)
    _energy(context)
    expected = force.getBiasState(context)
    force.add_volume()                           # refused: the System has no box
    with pytest.raises(mm.OpenMMException, match="periodic"):
        mm.Context(context.getSystem(), mm.VerletIntegrator(0.001), platform)
    assert force.getBiasState() == expected


# ---------------------------------------------------------------------------
# Copy, pickle, cast
# ---------------------------------------------------------------------------

def _sample_force():
    force = glued.Force(pbc=True, temperature=310.0, group=3)
    force.setName("sample")
    force.add_harmonic(force.add_distance([0, 1]), 100.0, 0.2)
    force.add_multithermal(310.0, 400.0, 3)
    return force


@pytest.mark.parametrize("how", [copy.copy, copy.deepcopy,
                                 lambda f: pickle.loads(pickle.dumps(f))])
def test_copies_are_complete_and_independent(how):
    force = _sample_force()
    clone = how(force)
    assert type(clone) is glued.Force
    assert mm.XmlSerializer.serialize(clone) == mm.XmlSerializer.serialize(force)
    assert clone.getForceGroup() == 3 and clone.getName() == "sample"
    assert clone._multithermal == force._multithermal and clone._temperature == 310.0
    clone.add_opes(0, sigma=0.1)                 # uses the copied temperature
    assert (clone.getNumBiases(), force.getNumBiases()) == (3, 2)


def test_copy_of_the_raw_class_and_copy_constructor(platform):
    force = gp.GluedForce()
    cv = force.addCollectiveVariable(GF.CV_DISTANCE, mm.vectori([0, 1]), mm.vectord([]))
    force.addBias(GF.BIAS_HARMONIC, mm.vectori([cv]), mm.vectord([50.0, 0.1]), mm.vectori([]))
    for clone in (copy.deepcopy(force), gp.GluedForce(force)):
        assert type(clone) is gp.GluedForce
        context = _context(clone, [[0, 0, 0], [0.3, 0, 0]], platform)
        assert _energy(context) == pytest.approx(0.5 * 50.0 * 0.2 ** 2)


def test_deepcopy_of_a_system_with_a_glued_force(platform):
    system = mm.System()
    system.addParticle(1.0)
    system.addParticle(1.0)
    force = glued.Force()
    force.add_harmonic(force.add_distance([0, 1]), 50.0, 0.1)
    system.addForce(force)
    context = mm.Context(copy.deepcopy(system), mm.VerletIntegrator(0.001), platform)
    context.setPositions([[0, 0, 0], [0.3, 0, 0]])
    assert _energy(context) == pytest.approx(1.0, rel=1e-6)


def test_cast_takes_over_the_object():
    """The proxy returned by deserialize() is usually temporary; it must not take the
    C++ object with it."""
    xml = mm.XmlSerializer.serialize(_sample_force())
    source = mm.XmlSerializer.deserialize(xml)
    force = GF.cast(source)
    assert force.thisown and not source.thisown
    del source
    gc.collect()
    ballast = [mm.XmlSerializer.deserialize(xml) for _ in range(50)]   # reuse freed memory
    assert force.getNumBiases() == 2 and force.getName() == "sample"
    del ballast

    system = mm.System()
    system.addForce(force)
    assert not force.thisown
    borrowed = GF.cast(system.getForce(0))
    assert borrowed.getNumBiases() == 2 and not borrowed.thisown
    assert GF.cast(borrowed) is borrowed
    assert GF.cast(mm.HarmonicBondForce()) is None


# ---------------------------------------------------------------------------
# Input checks and units
# ---------------------------------------------------------------------------

def test_quantities_are_converted():
    plain, units = glued.Force(temperature=300.0), glued.Force(temperature=300 * unit.kelvin)
    nm, angstrom, degree = unit.nanometer, unit.angstrom, unit.degree
    kcal = unit.kilocalorie_per_mole
    for force, a, k, h, r, e, t in (
            (plain, math.radians(60.0), 418.4, 4.184, 0.3, 0.1, 300.0),
            (units, 60 * degree, 1.0 * kcal / angstrom ** 2, 1.0 * kcal, 3.0 * angstrom,
             1.0 * angstrom, 300 * unit.kelvin)):
        phi, d = force.add_dihedral([0, 1, 2, 3]), force.add_distance([0, 1])
        force.add_coordination([0], [1, 2], r)
        force.add_rmsd([0, 1], [[e, e, e], [r, r, r]])
        force.add_harmonic(d, k, r)
        force.add_harmonic([d, d], [k, k], [r, e])
        force.add_upper_wall(phi, a, 10.0)
        force.add_metad(d, e, h, 100, grid_min=0.0, grid_max=r)
        force.add_opes(d, e, sigma_min=e, temperature=t)
        force.add_moving_restraint(d, [(0, k, r), (10, k, e)])
    for i in range(plain.getNumCollectiveVariables()):
        a, b = (f.getCollectiveVariableParameters(i) for f in (plain, units))
        assert a[:2] == b[:2] and a[2] == pytest.approx(b[2], rel=1e-9)
    for i in range(plain.getNumBiases()):
        a, b = (f.getBiasParameters(i) for f in (plain, units))
        assert a[:2] == b[:2] and a[3] == b[3] and a[2] == pytest.approx(b[2], rel=1e-9)
    positions = np.random.default_rng(0).random((6, 3))
    residues = [[0, 1, 2], [3, 4, 5]]
    for force, reference in ((plain, positions), (units, (positions * 10) * angstrom)):
        force.add_ermsd(residues, reference)
    last = plain.getNumCollectiveVariables() - 1
    np.testing.assert_allclose(units.getCollectiveVariableParameters(last)[2],
                               plain.getCollectiveVariableParameters(last)[2], rtol=1e-9)
    assert nm is unit.nanometer


def test_integers_are_not_truncated():
    force = glued.Force(temperature=300.0)
    cv = force.add_distance(np.array([0, 1]))          # numpy integers are fine
    force.add_harmonic(np.int64(cv), 1.0, 0.0)
    force.add_opes(cv, sigma=0.1, pace=5e2)            # and so is a whole float
    assert force.getBiasParameters(1)[3][1] == 500
    with pytest.raises(ValueError, match="integer"):
        force.add_distance([0, 1.7])
    with pytest.raises(ValueError, match="pace"):
        force.add_opes(cv, sigma=0.1, pace=10.5)
    with pytest.raises(ValueError, match="integer"):
        force.add_distance([0, "1"])


def _invalid(name):
    force = glued.Force(temperature=300.0)
    n = 6
    if name == "sigma_min above sigma":
        force.add_opes(force.add_distance([0, 1]), sigma=0.05, sigma_min=0.1)
    elif name == "fixed_uniform OPES without a sigma":
        force.addBias(gp.GluedForce.BIAS_OPES, [force.add_distance([0, 1])],
                      [2.5, 10.0, 0.0, 0.0], [1, 10])
    elif name == "distance with three atoms":
        force.add_distance([0, 1, 2])
    elif name == "angle with four atoms":
        force.add_angle([0, 1, 2, 3])
    elif name == "dihedral with five atoms":
        force.add_dihedral([0, 1, 2, 3, 4])
    elif name == "eRMSD with one residue":
        force.add_ermsd([[0, 1, 2]], np.eye(3))
    elif name == "volume without a box":
        force.add_volume()
    elif name == "cell without a box":
        force.add_cell(0)
    elif name == "observation of zero steps":
        force.add_multithermal(300.0, 400.0, 3, observation_steps=0)
    return force, n


@pytest.mark.parametrize("name", [
    "sigma_min above sigma", "fixed_uniform OPES without a sigma",
    "distance with three atoms", "angle with four atoms",
    "dihedral with five atoms", "eRMSD with one residue", "volume without a box",
    "cell without a box", "observation of zero steps"])
def test_invalid_definitions_are_rejected(platform, name):
    # Some are refused when they are added, the others when the Context is created.
    with pytest.raises((RuntimeError, mm.OpenMMException)):
        force, n = _invalid(name)
        _context(force, np.random.default_rng(1).random((n, 3)), platform)
