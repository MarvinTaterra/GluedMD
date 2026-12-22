"""
Regression tests for the December 2026 correctness audit.

Each test pins one defect that was fixed:

* rational switching function: value and derivative near r = r0 and at large r
  (coordination and contact map), in mixed precision
* six-membered ring puckering: exact gradient
* EDS: the default pace adapts; pace < 2 is rejected
* walls: plain polynomial wall by default
* OPES multithermal: the bias does not depend on the zero of the energy
* position / RMSD / gyration / centre-of-mass CVs under periodic wrapping
* CV atom indices after Context.loadCheckpoint()
* PBMetaD: no force outside a non-periodic grid
* parameter validation (switch exponents, ring components, grid resolution, ...)
* a Context may be destroyed after its System
* each platform is registered once

The eRMSD gradient, the secondary-structure definition and the OPES
fixed-sigma floor are covered in their own test files.
"""
import gc
import inspect
import math

import numpy as np
import pytest
import openmm as mm
from openmm import unit

import glued
import gluedplugin as gp

KJ = unit.kilojoule_per_mole
KJNM = unit.kilojoule_per_mole / unit.nanometer
KB = 0.0083144621


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _context(force, positions, platform, precision="double", masses=1.0, box=None,
             integrator=None, extra_forces=()):
    system = mm.System()
    n = len(positions)
    for i in range(n):
        system.addParticle(masses if np.isscalar(masses) else masses[i])
    if box is not None:
        system.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0),
                                            mm.Vec3(0, 0, box))
    for extra in extra_forces:
        system.addForce(extra)
    system.addForce(force)
    ctx = mm.Context(system, integrator or mm.VerletIntegrator(1e-6), platform,
                     {"Precision": precision})
    ctx.setPositions([mm.Vec3(*map(float, p)) for p in positions])
    return ctx


def _energy(ctx, groups=-1):
    return ctx.getState(getEnergy=True, groups=groups).getPotentialEnergy().value_in_unit(KJ)


def _forces(ctx):
    return np.array(ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(KJNM))


def _rational(x, n, m):
    """s(x) = (1 - x^n)/(1 - x^m) and ds/dx, evaluated without cancellation."""
    if abs(x - 1.0) < 1e-6:
        e = x - 1.0
        s = n / m * (1.0 + 0.5 * (n - m) * e)
        return s, n * (n - m) / (2.0 * m)
    lx = math.log(x)
    if x < 1.0:
        num, den = -math.expm1(n * lx), -math.expm1(m * lx)
        dnum, dden = -n * x ** (n - 1), -m * x ** (m - 1)
    else:   # divide numerator and denominator by x^m to stay finite at large x
        num = math.exp(-m * lx) - math.exp((n - m) * lx)
        den = math.exp(-m * lx) - 1.0
        dnum = -m * math.exp(-(m + 1) * lx) - (n - m) * math.exp((n - m - 1) * lx)
        dden = -m * math.exp(-(m + 1) * lx)
    return num / den, (dnum * den - num * dden) / (den * den)


X_SCAN = [0.3, 0.8, 0.99, 0.999, 0.9999, 1.0, 1.0001, 1.001, 1.01, 1.2, 2.0, 30.0]


# ---------------------------------------------------------------------------
# Switching function (coordination, contact map)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,m", [(6, 12), (8, 12), (5.5, 11.3)])
def test_coordination_switch_value_and_derivative(platform, n, m):
    """The removable singularity at r = r0 used to cost up to 28% of the force."""
    r0 = 0.3
    for x in X_SCAN:
        f = glued.Force()
        cv = f.add_coordination([0], [1], r0, n, m)
        f.add_linear(cv, 1.0)                       # V = s  ->  F = -ds/dr
        ctx = _context(f, [[0, 0, 0], [r0 * x, 0, 0]], platform, precision="mixed")
        state = ctx.getState(getPositions=True, getForces=True, getEnergy=True)
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        x_actual = float(pos[1][0] - pos[0][0]) / r0   # positions are stored in float
        s_ref, ds_ref = _rational(x_actual, n, m)
        s = f.getLastCVValues(ctx)[cv]
        fx = state.getForces(asNumpy=True).value_in_unit(KJNM)[1][0]
        assert s == pytest.approx(s_ref, rel=2e-6, abs=1e-7), f"value at x={x}"
        assert -fx * r0 == pytest.approx(ds_ref, rel=5e-5, abs=1e-7), f"derivative at x={x}"


def test_coordination_far_pairs_stay_finite(platform):
    """x^m overflowed single precision for distant pairs and produced huge forces."""
    r0 = 0.05
    for x in [200.0, 3000.0, 1e5]:
        for precision in ("mixed", "double"):
            f = glued.Force()
            cv = f.add_coordination([0], [1], r0, 6, 12)
            f.add_linear(cv, 1.0)
            ctx = _context(f, [[0, 0, 0], [r0 * x, 0, 0]], platform, precision=precision)
            F = _forces(ctx)
            s = f.getLastCVValues(ctx)[cv]
            assert np.all(np.isfinite(F)) and math.isfinite(s)
            assert 0.0 <= s < 1e-12 and np.abs(F).max() < 1e-9, (x, precision, s, F)


def test_contact_map_switch_at_r0(platform):
    """The contact-map switch returned a zero derivative exactly at d = r0."""
    r0, n, m = 0.3, 6, 12
    for x in X_SCAN:
        f = glued.Force()
        cv = f.add_contact_map([0, 1], r0=r0, n=n, m=m)
        f.add_linear(cv, 1.0)
        ctx = _context(f, [[0, 0, 0], [r0 * x, 0, 0]], platform, precision="mixed")
        state = ctx.getState(getPositions=True, getForces=True)
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        s_ref, ds_ref = _rational(float(pos[1][0] - pos[0][0]) / r0, n, m)
        fx = state.getForces(asNumpy=True).value_in_unit(KJNM)[1][0]
        assert f.getLastCVValues(ctx)[cv] == pytest.approx(s_ref, rel=2e-6, abs=1e-7)
        assert -fx * r0 == pytest.approx(ds_ref, rel=5e-5, abs=1e-7), f"derivative at x={x}"
    # exactly at r0 the slope is n(n-m)/(2m), not zero
    assert _rational(1.0, n, m)[1] == pytest.approx(-1.5)


# ---------------------------------------------------------------------------
# Ring puckering
# ---------------------------------------------------------------------------

def test_six_ring_puckering_gradient(platform):
    """Cremer-Pople Q, theta, phi: the analytic gradient was 3-8% off."""
    rng = np.random.default_rng(4)
    ang = np.arange(6) * math.pi / 3
    ring = np.stack([0.14 * np.cos(ang), 0.14 * np.sin(ang),
                     0.025 * np.array([1, -1, 1, -1, 1, -1.0])], axis=1)
    ring += rng.normal(0, 0.01, ring.shape) + 1.0
    for component in (0, 1, 2):
        f = glued.Force()
        cv = f.add_puckering(list(range(6)), component)
        f.add_linear(cv, 1.0)
        ctx = _context(f, ring, platform)
        analytic = -_forces(ctx)                    # dCV/dx
        numeric = np.zeros_like(analytic)
        h = 1e-5
        for a in range(6):
            for c in range(3):
                vals = []
                for sign in (+1, -1):
                    p = ring.copy()
                    p[a, c] += sign * h
                    ctx.setPositions(p.tolist())
                    ctx.getState(getEnergy=True)
                    vals.append(f.getLastCVValues(ctx)[cv])
                d = vals[0] - vals[1]
                if component > 0:                   # angles: undo a 2*pi wrap
                    d = (d + math.pi) % (2 * math.pi) - math.pi
                numeric[a, c] = d / (2 * h)
        scale = np.abs(numeric).max()
        assert scale > 0.1
        assert np.abs(analytic - numeric).max() < 2e-6 * scale, f"component {component}"
        # a puckering coordinate is invariant under translation (CV gradients are
        # stored in single precision, hence the tolerance)
        assert np.abs(analytic.sum(axis=0)).max() < 3e-7 * scale


# ---------------------------------------------------------------------------
# EDS and walls: defaults
# ---------------------------------------------------------------------------

def test_eds_default_pace_adapts(platform):
    """With the old default pace of 1 the coupling stayed exactly zero forever."""
    assert inspect.signature(glued.Force.add_eds).parameters["pace"].default == 500
    f = glued.Force(temperature=300.0)
    cv = f.add_position(0, 0)
    f.add_eds(cv, 0.15)
    f.setForceGroup(1)
    well = mm.CustomExternalForce("250*(x*x+y*y+z*z)")
    well.addParticle(0, [])
    integ = mm.LangevinMiddleIntegrator(300, 10.0, 0.002)
    integ.setRandomNumberSeed(3)
    ctx = _context(f, [[0, 0, 0]], platform, masses=12.0, integrator=integ,
                   extra_forces=[well])
    assert _energy(ctx, {1}) == 0.0
    integ.step(4001)                                # eight averaging periods
    ctx.setPositions([[0.0, 0, 0]])
    e_at_0 = _energy(ctx, {1})
    ctx.setPositions([[0.1, 0, 0]])
    e_at_01 = _energy(ctx, {1})
    coupling = (e_at_01 - e_at_0) / 0.1             # the bias is linear in the CV
    assert abs(coupling) > 1.0, f"EDS coupling did not move ({coupling} kJ/mol/nm)"
    assert coupling < 0.0, "the coupling should push the CV up towards its target"


def test_eds_rejects_pace_below_two(platform):
    f = glued.Force(temperature=300.0)
    cv = f.add_position(0, 0)
    with pytest.raises(ValueError):
        f.add_eds(cv, 0.2, pace=1)
    with pytest.raises(Exception, match="EDS"):
        f.addBias(gp.GluedForce.BIAS_EDS, [cv], [0.2, 60.0, 2.494], [1])
    f.add_eds(cv, 0.2, pace=2)


def test_wall_default_is_plain_polynomial(platform):
    """The default used to multiply the wall by exp(delta)."""
    f = glued.Force()
    cv = f.add_position(0, 0)
    f.add_upper_wall(cv, 0.5, 100.0)
    f.add_lower_wall(cv, -0.5, 40.0, n=4)
    ctx = _context(f, [[0.8, 0, 0]], platform)
    assert _energy(ctx) == pytest.approx(100.0 * 0.3 ** 2, rel=1e-9)
    assert _forces(ctx)[0][0] == pytest.approx(-2 * 100.0 * 0.3, rel=1e-9)
    ctx.setPositions([[-0.75, 0, 0]])
    assert _energy(ctx) == pytest.approx(40.0 * 0.25 ** 4, rel=1e-9)
    ctx.setPositions([[0.1, 0, 0]])
    assert _energy(ctx) == 0.0
    # an explicit eps still gives the exponentially stiffened wall
    g = glued.Force()
    cv = g.add_position(0, 0)
    g.add_upper_wall(cv, 0.5, 100.0, eps=2.0)
    ctx = _context(g, [[0.8, 0, 0]], platform)
    assert _energy(ctx) == pytest.approx(100.0 * 0.09 * math.exp(0.6), rel=1e-9)


# ---------------------------------------------------------------------------
# OPES multithermal initialisation
# ---------------------------------------------------------------------------

def _multithermal_bias(platform, offset, betas, kT0):
    """Bias at a second configuration after initialising at the first one."""
    def system_forces():
        forces = []
        bond = mm.HarmonicBondForce()
        bond.addBond(0, 1, 0.15, 800.0)
        bond.addBond(1, 2, 0.15, 800.0)
        forces.append(bond)
        if offset:
            shift = mm.CustomExternalForce("c0")
            shift.addGlobalParameter("c0", offset)
            shift.addParticle(0, [])
            forces.append(shift)
        return forces
    first = [[0, 0, 0], [0.15, 0, 0], [0.30, 0, 0]]
    second = [[0, 0, 0], [0.20, 0, 0], [0.41, 0, 0]]    # 2.44 kJ/mol higher
    f = glued.Force()
    u = f.add_energy_cv()
    f.addBias(gp.GluedForce.BIAS_OPES_MULTITHERMAL, [u], [kT0] + list(betas), [1000])
    f.setForceGroup(1)
    integ = mm.VerletIntegrator(1e-7)
    ctx = _context(f, first, platform, masses=1000.0, integrator=integ,
                   extra_forces=system_forces())
    before = _energy(ctx, {1})
    integ.step(1)                                   # first update: records U_0 only
    ctx.setPositions(second)
    return before, _energy(ctx, {1})


def test_multithermal_bias_independent_of_energy_zero(platform):
    """With dF_l = 0 a large |U| put all weight on one ladder state (constant bias)."""
    kT0 = KB * 300.0
    betas = [1.0 / (KB * T) for T in (300.0, 400.0, 500.0, 600.0)]
    dU = 0.5 * 800.0 * (0.05 ** 2 + 0.06 ** 2)
    expected = -kT0 * math.log(np.mean([math.exp(-(b - betas[0]) * dU) for b in betas]))
    assert abs(expected) > 0.3
    for offset in (0.0, -2.0e5, 3.0e4):
        before, bias = _multithermal_bias(platform, offset, betas, kT0)
        assert before == 0.0, "no bias before the first update"
        assert bias == pytest.approx(expected, abs=2e-6), f"energy offset {offset}"


# ---------------------------------------------------------------------------
# Periodic wrapping and atom reordering
# ---------------------------------------------------------------------------

def _lj_system(n_side=8, box=3.0):
    n = n_side ** 3
    grid = (np.arange(n_side) + 0.5) * (box / n_side)
    pos = np.array([[x, y, z] for x in grid for y in grid for z in grid])
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0),
                                        mm.Vec3(0, 0, box))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(1.0)
    for _ in range(n):
        system.addParticle(39.9)
        nb.addParticle(0.0, 0.30, 0.8)
    system.addForce(nb)
    return system, nb, pos


def test_absolute_coordinate_cvs_survive_periodic_wrapping(platform):
    """OpenMM wraps molecules into the box when it reorders atoms; CVs that read
    absolute coordinates (position, RMSD, gyration, centres of mass) jumped by a
    box length when that happened."""
    box = 3.0
    system, nb, pos = _lj_system(box=box)
    bonds = mm.HarmonicBondForce()
    for a, b in [(0, 1), (1, 2), (2, 3)]:           # one bonded four-atom molecule
        bonds.addBond(a, b, box / 8, 5000.0)
        nb.addException(a, b, 0.0, 0.3, 0.0)
    system.addForce(bonds)
    mol = [0, 1, 2, 3]
    ref = pos[mol].copy()
    f = glued.Force(pbc=True)
    cvs = {
        "position": f.add_position(100, 0),
        "rmsd": f.add_rmsd(mol, ref.tolist()),
        "gyration": f.add_gyration(mol),
        "gyration (3 molecules)": f.add_gyration([200, 201, 202]),
        "com distance": f.add_com_distance([200, 201], mol),
    }
    system.addForce(f)
    integ = mm.VerletIntegrator(0.002)
    ctx = mm.Context(system, integ, platform, {"Precision": "mixed"})
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300, 3)
    # a uniform drift carries every atom through the box several times
    vel = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
        unit.nanometer / unit.picosecond)
    vel = np.array(vel) - np.array(vel).mean(axis=0) + np.array([2.0, 0.7, 0.0])
    ctx.setVelocities(vel)
    worst = dict.fromkeys(cvs, 0.0)
    for _ in range(12):
        integ.step(250)
        state = ctx.getState(getPositions=True, getEnergy=True)
        x = np.array(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        values = f.getLastCVValues(ctx)
        centre = x[mol].mean(axis=0)
        d = centre - x[[200, 201]].mean(axis=0)
        d -= box * np.round(d / box)
        c3 = x[[200, 201, 202]].mean(axis=0)
        truth = {
            "position": x[100, 0],
            "rmsd": math.sqrt(((x[mol] - ref) ** 2).sum() / 4),
            "gyration": math.sqrt(((x[mol] - centre) ** 2).sum() / 4),
            "com distance": float(np.linalg.norm(d)),
            "gyration (3 molecules)": math.sqrt(((x[[200, 201, 202]] - c3) ** 2).sum() / 3),
        }
        for name, idx in cvs.items():
            worst[name] = max(worst[name], abs(values[idx] - truth[name]))
    assert x[100, 0] - pos[100, 0] > 3 * box, "test did not move atoms across the box"
    for name, err in worst.items():
        assert err < 2e-3, f"{name}: off by {err:.3f} nm after wrapping"


def test_cvs_correct_after_load_checkpoint(platform):
    """loadCheckpoint() restores an older atom order without the usual reorder
    notification; CVs then read the wrong atoms until the next reorder."""
    box = 3.0
    system, nb, pos = _lj_system(box=box)
    f = glued.Force(pbc=True)
    pairs = [(3, 300), (17, 411), (88, 207), (5, 499)]
    cvs = [f.add_distance([a, b]) for a, b in pairs]
    system.addForce(f)
    integ = mm.LangevinMiddleIntegrator(600, 1.0, 0.004)
    integ.setRandomNumberSeed(5)
    ctx = mm.Context(system, integ, platform, {"Precision": "mixed"})
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(600, 3)

    def worst_error():
        state = ctx.getState(getPositions=True, getEnergy=True)
        x = np.array(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        values = f.getLastCVValues(ctx)
        err = 0.0
        for cv, (a, b) in zip(cvs, pairs):
            d = x[b] - x[a]
            d -= box * np.round(d / box)
            err = max(err, abs(values[cv] - float(np.linalg.norm(d))))
        return err

    integ.step(600)
    assert worst_error() < 1e-4
    checkpoint = ctx.createCheckpoint()
    integ.step(3000)                                # atoms are re-sorted meanwhile
    assert worst_error() < 1e-4
    ctx.loadCheckpoint(checkpoint)
    assert worst_error() < 1e-4, "stale atom indices right after loadCheckpoint"
    integ.step(10)
    assert worst_error() < 1e-4, "stale atom indices 10 steps after loadCheckpoint"


# ---------------------------------------------------------------------------
# PBMetaD outside the grid
# ---------------------------------------------------------------------------

def test_pbmetad_no_force_outside_nonperiodic_grid(platform):
    """Outside the grid the energy is constant, so the force must vanish."""
    f = gp.GluedForce()
    cv = f.addCollectiveVariable(gp.GluedForce.CV_POSITION, mm.vectori([0]), mm.vectord([0]))
    #                              height gamma kT   sigma lo   hi      pace bins periodic
    f.addBias(gp.GluedForce.BIAS_PBMETAD, mm.vectori([cv]),
              mm.vectord([1.0, 0.0, 2.494, 0.05, 0.0, 1.0]), mm.vectori([1, 100, 0]))
    integ = mm.VerletIntegrator(1e-7)
    ctx = _context(f, [[0.97, 0, 0]], platform, masses=1000.0, integrator=integ)
    integ.step(4)                                   # hills at x = 0.97, near the edge
    ctx.setPositions([[0.95, 0, 0]])
    inside = abs(_forces(ctx)[0][0])
    assert inside > 1.0, "expected a bias force inside the grid"
    for x in (1.0001, 1.2, 5.0, -0.3):
        ctx.setPositions([[x, 0, 0]])
        assert _forces(ctx)[0][0] == 0.0, f"force outside the grid at x={x}"
        assert math.isfinite(_energy(ctx))


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------

def _builds(setup, platform, n_atoms=6):
    f = glued.Force()
    setup(f)
    pos = [[0.1 * i, 0.03 * (i % 2), 0.02 * (i % 3)] for i in range(n_atoms)]
    ctx = _context(f, pos, platform)
    ctx.getState(getEnergy=True)


RAW = gp.GluedForce
INVALID = {
    "coordination r0 = 0": lambda f: f.add_coordination([0], [1], 0.0),
    "coordination n = m": lambda f: f.add_coordination([0], [1], 0.3, 6, 6),
    "coordination m < n": lambda f: f.add_coordination([0], [1], 0.3, 12, 6),
    "coordination n = 0": lambda f: f.add_coordination([0], [1], 0.3, 0, 12),
    "contact map r0 < 0": lambda f: f.add_contact_map([0, 1], r0=-0.3),
    "contact map n = m": lambda f: f.add_contact_map([0, 1], r0=0.3, n=6, m=6),
    "five-ring puckering component 2": lambda f: f.add_puckering([0, 1, 2, 3, 4], 2),
    "six-ring puckering component 3": lambda f: f.add_puckering([0, 1, 2, 3, 4, 5], 3),
    "dipole component 7": lambda f: f.addCollectiveVariable(
        RAW.CV_DIPOLE, [0, 1], [0.5, -0.5, 7]),
    "MetaD grid coarser than sigma": lambda f: f.add_metad(
        f.add_position(0, 0), 0.05, 1.0, 10, grid_min=-1, grid_max=1, bins=20, temperature=300),
    "PBMetaD grid coarser than sigma": lambda f: f.addBias(
        RAW.BIAS_PBMETAD, [f.add_position(0, 0)], [1.0, 0.0, 2.494, 0.05, 0.0, 1.0], [10, 5, 0]),
    "MaxEnt error type 2": lambda f: f.addBias(
        RAW.BIAS_MAXENT, [f.add_position(0, 0)], [2.494, 0.0, 1.0, 0.1, 1.0, 10.0], [10, 0, 2]),
}
VALID = {
    "coordination": lambda f: f.add_coordination([0], [1], 0.3, 6, 12),
    "coordination, fractional exponents": lambda f: f.add_coordination([0], [1], 0.3, 5.5, 11.3),
    "contact map": lambda f: f.add_contact_map([0, 1], r0=0.3, n=6, m=12),
    "five-ring puckering": lambda f: f.add_puckering([0, 1, 2, 3, 4], 1),
    "six-ring puckering": lambda f: f.add_puckering([0, 1, 2, 3, 4, 5], 2),
    "dipole": lambda f: f.addCollectiveVariable(RAW.CV_DIPOLE, [0, 1], [0.5, -0.5, 3]),
    "MetaD grid at sigma": lambda f: f.add_metad(
        f.add_position(0, 0), 0.05, 1.0, 10, grid_min=-1, grid_max=1, bins=40, temperature=300),
    "PBMetaD grid at sigma": lambda f: f.addBias(
        RAW.BIAS_PBMETAD, [f.add_position(0, 0)], [1.0, 0.0, 2.494, 0.05, 0.0, 1.0], [10, 20, 0]),
    "MaxEnt Laplace errors": lambda f: f.addBias(
        RAW.BIAS_MAXENT, [f.add_position(0, 0)], [2.494, 0.0, 1.0, 0.1, 1.0, 10.0], [10, 0, 1]),
}


@pytest.mark.parametrize("name", sorted(INVALID))
def test_invalid_definitions_are_rejected(platform, name):
    # RuntimeError: rejected by GluedForce; OpenMMException: rejected when the
    # Context is built. A TypeError would be a mistake in this test, not a rejection.
    with pytest.raises((RuntimeError, ValueError, mm.OpenMMException)):
        _builds(INVALID[name], platform)


@pytest.mark.parametrize("name", sorted(VALID))
def test_valid_definitions_are_accepted(platform, name):
    _builds(VALID[name], platform)


# ---------------------------------------------------------------------------
# Object lifetime and platform registration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bias", ["none", "harmonic", "opes"])
def test_context_may_outlive_its_system(platform, bias):
    """Python frees objects in no fixed order at interpreter exit (or when a
    traceback keeps a Context alive). Destroying the Context after its System used
    to write into the freed Force and corrupt the heap."""
    system = mm.System()
    for _ in range(3):
        system.addParticle(1.0)
    f = gp.GluedForce()
    f.addCollectiveVariable(gp.GluedForce.CV_DISTANCE, mm.vectori([0, 1]), mm.vectord())
    if bias == "harmonic":
        f.addBias(gp.GluedForce.BIAS_HARMONIC, mm.vectori([0]), mm.vectord([10.0, 1.0]),
                  mm.vectori())
    elif bias == "opes":
        f.addBias(gp.GluedForce.BIAS_OPES, mm.vectori([0]),
                  mm.vectord([2.479, 10.0, 0.25, 0.01]), mm.vectori([0, 1, 1000]))
    system.addForce(f)
    integ = mm.VerletIntegrator(0.001)
    ctx = mm.Context(system, integ, platform)
    ctx.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(1, 0, 0), mm.Vec3(5, 5, 5)])
    integ.step(2)
    # Drop the wrapper's keep-alive reference so the System (and with it the
    # GluedForce) really is destroyed first.
    ctx._system = None
    del f, system
    gc.collect()
    del ctx
    gc.collect()
    # The heap is still intact: build and use another Context.
    f2 = glued.Force()
    cv = f2.add_distance([0, 1])
    ctx2 = _context(f2, [[0, 0, 0], [0.3, 0, 0]], platform)
    ctx2.getState(getEnergy=True)
    assert f2.getLastCVValues(ctx2)[cv] == pytest.approx(0.3)


def test_each_platform_is_registered_once():
    names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    assert len(names) == len(set(names)), f"duplicate platform registration: {names}"
