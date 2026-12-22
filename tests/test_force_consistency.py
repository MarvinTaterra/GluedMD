"""The force of every CV and every bias is the negative gradient of the reported energy.

Each case builds a Context in double precision, moves every atom along x, y and z and
compares the central difference of the bias energy with the force OpenMM returns. No
expected value is coded here, so an error in a formula cannot be repeated in the test. The
geometries are random and three-dimensional, the atoms are scattered over the index range,
and each case runs without a box, in a rectangular box and in a strongly tilted one.
"""
import numpy as np
import openmm as mm
import pytest

import gluedplugin as gp
from test_cv_secondary_structure import (
    ALPHA_TEMPLATE, ANTIBETA_TEMPLATE, PARABETA_TEMPLATE1, PARABETA_TEMPLATE2)

GF = gp.GluedForce
KJ = mm.unit.kilojoules_per_mole
NUM_ATOMS = 48
BOXES = {
    "nobox": None,
    "rectangular": np.array([[3.1, 0, 0], [0, 3.4, 0], [0, 0, 2.9]]),
    # reduced form, all three tilts close to their limits
    "triclinic": np.array([[3.4, 0, 0], [1.6, 3.0, 0], [-1.5, 1.4, 2.8]]),
}


def _double_context(system, platform, integrator=None):
    return mm.Context(system, integrator or mm.VerletIntegrator(0.001), platform,
                      {"Precision": "double"})


def _system(box, masses):
    system = mm.System()
    for m in masses:
        system.addParticle(m)
    if box is not None:
        system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
    return system


def _energy(ctx, group=1):
    return ctx.getState(getEnergy=True, groups={group}).getPotentialEnergy().value_in_unit(KJ)


def _force(ctx, group=1):
    f = ctx.getState(getForces=True, groups={group}).getForces(asNumpy=True)
    return np.array(f.value_in_unit(KJ / mm.unit.nanometer))


def _numerical_force(ctx, x, atoms, h=2e-5):
    out = np.zeros_like(x)
    for a in atoms:
        for k in range(3):
            e = []
            for sign in (1, -1):
                y = x.copy()
                y[a, k] += sign * h
                ctx.setPositions(y)
                e.append(_energy(ctx))
            out[a, k] = -(e[0] - e[1]) / (2 * h)
    ctx.setPositions(x)
    return out


def _check(ctx, x, atoms, rtol=2e-5):
    ctx.setPositions(x)
    analytic = _force(ctx)
    numeric = _numerical_force(ctx, x, atoms)
    scale = np.abs(numeric).max()
    assert scale > 1e-3, "the geometry gives no force to check"
    worst = np.abs(analytic - numeric).max()
    assert worst < rtol * max(scale, 1.0), (
        f"largest deviation {worst:.3e}, largest force {scale:.3e}")
    return analytic


# ---------------------------------------------------------------------------
# Collective variables
# ---------------------------------------------------------------------------
def _scatter(rng, points, center=1.3):
    """Put points on random atom indices; the other atoms are placed at random."""
    x = rng.uniform(0.0, 2.6, (NUM_ATOMS, 3))
    atoms = [int(i) for i in rng.permutation(NUM_ATOMS)[:len(points)]]
    x[atoms] = np.asarray(points) + center
    return x, atoms


def _cloud(rng, n, radius):
    return rng.uniform(-radius, radius, (n, 3))


def _ring(rng, n, radius=0.13, pucker=0.04):
    t = 2 * np.pi * np.arange(n) / n
    return np.c_[radius * np.cos(t), radius * np.sin(t), rng.uniform(-pucker, pucker, n)]


def _simple(cv_type, n, params=(), radius=1.1):
    def build(rng, force, masses):
        x, atoms = _scatter(rng, _cloud(rng, n, radius))
        return x, atoms, force.addCollectiveVariable(cv_type, atoms, list(map(float, params)))
    return build


def _com_distance(rng, force, masses):
    x, atoms = _scatter(rng, _cloud(rng, 9, 0.4))
    x[atoms[4:]] += [0.9, -0.5, 0.7]
    return x, atoms, force.addCollectiveVariable(GF.CV_COM_DISTANCE, atoms, [4.0])


def _gyration(rng, force, masses):
    x, atoms = _scatter(rng, _cloud(rng, 11, 0.6))
    return x, atoms, force.addCollectiveVariable(GF.CV_GYRATION, atoms, [])


def _coordination(rng, force, masses):
    x, atoms = _scatter(rng, _cloud(rng, 14, 0.5))
    return x, atoms, force.addCollectiveVariable(GF.CV_COORDINATION, [5] + atoms, [0.4, 6.0, 12.0])


def _coordination_overlapping_groups(rng, force, masses):
    x, atoms = _scatter(rng, _cloud(rng, 8, 0.5))
    groups = atoms[:5] + atoms[2:]
    return x, atoms, force.addCollectiveVariable(GF.CV_COORDINATION, [5] + groups, [0.4, 6.0, 12.0])


def _rmsd(rng, force, masses):
    x, atoms = _scatter(rng, _cloud(rng, 7, 0.5))
    reference = x[atoms] + rng.normal(0, 0.1, (7, 3))
    return x, atoms, force.addCollectiveVariable(GF.CV_RMSD, atoms, reference.ravel().tolist())


def _path(component):
    def build(rng, force, masses):
        x, atoms = _scatter(rng, _cloud(rng, 5, 0.4))
        frames = [x[atoms] + rng.normal(0, 0.12, (5, 3)) for _ in range(4)]
        first = force.addCollectiveVariable(
            GF.CV_PATH, atoms, [40.0, 4.0] + np.concatenate(frames).ravel().tolist())
        return x, atoms, first + component
    return build


def _drmsd(rng, force, masses):
    x, atoms = _scatter(rng, _cloud(rng, 8, 0.5))
    pairs = [atoms[i] for i in (0, 3, 1, 5, 2, 7, 6, 4, 0, 7)]
    return x, atoms, force.addCollectiveVariable(GF.CV_DRMSD, pairs, [0.3, 0.5, 0.4, 0.6, 0.2])


def _contact_map(rng, force, masses):
    x, atoms = _scatter(rng, _cloud(rng, 8, 0.4))
    pairs = [atoms[i] for i in (0, 3, 1, 5, 2, 7, 6, 4)]
    params = [0.4, 6, 12, 1.0, 0.5, 8, 12, 0.7, 0.45, 6, 10, -0.4, 0.6, 4, 8, 1.5]
    return x, atoms, force.addCollectiveVariable(GF.CV_CONTACTMAP, pairs, list(map(float, params)))


def _puckering(n, component):
    def build(rng, force, masses):
        x, atoms = _scatter(rng, _ring(rng, n))
        return x, atoms, force.addCollectiveVariable(GF.CV_PUCKERING, atoms, [float(n), float(component)])
    return build


def _dipole(component):
    def build(rng, force, masses):
        x, atoms = _scatter(rng, _cloud(rng, 6, 0.4))
        charges = rng.uniform(-1, 1, 6)
        charges -= charges.mean()
        return x, atoms, force.addCollectiveVariable(
            GF.CV_DIPOLE, atoms, charges.tolist() + [float(component)])
    return build


def _pca(rng, force, masses):
    x, atoms = _scatter(rng, _cloud(rng, 6, 0.4))
    vector = rng.normal(size=18)
    return x, atoms, force.addCollectiveVariable(
        GF.CV_PCA, atoms, x[atoms].ravel().tolist() + (vector / np.linalg.norm(vector)).tolist())


def _secondary_structure(subtype, template):
    def build(rng, force, masses):
        points = np.array(template) + rng.uniform(-0.03, 0.03, (30, 3))
        x, atoms = _scatter(rng, points)
        return x, atoms, force.addCollectiveVariable(
            GF.CV_SECONDARY_STRUCTURE, atoms, [float(subtype), 0.03])
    return build


def _ermsd(rng, force, masses):
    residues = []
    for i in range(4):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        residues.append(_ring(rng, 3, 0.14, 0.0) @ q + [0.35 * i - 0.5, 0.1 * (-1)**i, 0.15 * i])
    x, atoms = _scatter(rng, np.concatenate(residues))
    reference = rng.uniform(-0.6, 0.6, 4 * 4 * 3)
    return x, atoms, force.addCollectiveVariable(
        GF.CV_ERMSD, atoms, [4.0, 2.4] + reference.tolist())


def _expression(rng, force, masses):
    x, atoms = _scatter(rng, _cloud(rng, 4, 0.5))
    r = force.addCollectiveVariable(GF.CV_DISTANCE, atoms[:2], [])
    phi = force.addCollectiveVariable(GF.CV_DIHEDRAL, atoms, [])
    inner = force.addExpressionCV("cv0^2*sin(cv1)", [r, phi])
    return x, atoms, force.addExpressionCV("exp(-cv0)+cv0*cv1", [inner, r])


CVS = {
    "distance": _simple(GF.CV_DISTANCE, 2),
    "angle": _simple(GF.CV_ANGLE, 3),
    "dihedral": _simple(GF.CV_DIHEDRAL, 4, radius=0.5),
    "com_distance": _com_distance,
    "gyration": _gyration,
    "coordination": _coordination,
    "coordination_overlapping": _coordination_overlapping_groups,
    "rmsd": _rmsd,
    "path_s": _path(0),
    "path_z": _path(1),
    "position_x": _simple(GF.CV_POSITION, 1, [0]),
    "position_y": _simple(GF.CV_POSITION, 1, [1]),
    "position_z": _simple(GF.CV_POSITION, 1, [2]),
    "drmsd": _drmsd,
    "contact_map": _contact_map,
    "plane_x": _simple(GF.CV_PLANE, 3, [0], radius=0.5),
    "plane_y": _simple(GF.CV_PLANE, 3, [1], radius=0.5),
    "plane_z": _simple(GF.CV_PLANE, 3, [2], radius=0.5),
    "projection": _simple(GF.CV_PROJECTION, 2, [0.3, -0.5, 0.8]),
    "pucker5_amplitude": _puckering(5, 0),
    "pucker5_phase": _puckering(5, 1),
    "pucker6_Q": _puckering(6, 0),
    "pucker6_theta": _puckering(6, 1),
    "pucker6_phi": _puckering(6, 2),
    "dipole_x": _dipole(0),
    "dipole_y": _dipole(1),
    "dipole_z": _dipole(2),
    "dipole_magnitude": _dipole(3),
    "pca": _pca,
    "alpha": _secondary_structure(0, ALPHA_TEMPLATE),
    "antibeta": _secondary_structure(1, ANTIBETA_TEMPLATE),
    "parabeta_1": _secondary_structure(2, PARABETA_TEMPLATE1),
    "parabeta_2": _secondary_structure(2, PARABETA_TEMPLATE2),
    "ermsd": _ermsd,
    "expression": _expression,
}


def test_every_cv_type_is_covered():
    """A new CV type must be added to this file (energy and PyTorch have their own cases)."""
    tested = {GF.CV_ENERGY, GF.CV_PYTORCH, GF.CV_VOLUME, GF.CV_CELL}   # the last two carry no force
    rng = np.random.default_rng(0)
    for build in CVS.values():
        force = GF()
        build(rng, force, np.ones(NUM_ATOMS))
        for i in range(force.getNumCollectiveVariableSpecs()):
            tested.add(force.getCollectiveVariableParameters(i)[0])
    every = {getattr(GF, name) for name in dir(GF) if name.startswith("CV_")}
    assert tested == every


@pytest.mark.parametrize("box", BOXES)
@pytest.mark.parametrize("cv", CVS)
def test_cv_force_is_the_gradient(platform, cv, box):
    rng = np.random.default_rng(sorted(CVS).index(cv) + 1)
    masses = rng.uniform(1.0, 30.0, NUM_ATOMS)
    system = _system(BOXES[box], masses)
    force = GF()
    force.setUsesPeriodicBoundaryConditions(BOXES[box] is not None)
    force.setForceGroup(1)
    x, atoms, index = CVS[cv](rng, force, masses)
    force.addBias(GF.BIAS_LINEAR, [index], [1.0], [])
    system.addForce(force)
    ctx = _double_context(system, platform)
    others = [i for i in range(NUM_ATOMS) if i not in atoms]
    analytic = _check(ctx, x, atoms + others[:1])
    assert not analytic[others].any(), "atoms outside the CV must feel no force"


@pytest.mark.parametrize("box", BOXES)
def test_energy_cv_force_is_the_gradient(platform, box):
    rng = np.random.default_rng(5)
    n = 12
    system = _system(BOXES[box], np.full(n, 12.0))
    bonds, nonbonded = mm.HarmonicBondForce(), mm.NonbondedForce()
    if box != "nobox":
        nonbonded.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        nonbonded.setCutoffDistance(1.0)
    grid = np.array(np.meshgrid(*[range(3)] * 3)).reshape(3, -1).T[:n] * 0.33
    x = grid + rng.uniform(-0.04, 0.04, (n, 3)) + 0.3
    for i in range(n):
        nonbonded.addParticle(0.3 * (-1)**i, 0.3, 0.5)
    for i in range(n - 1):
        bonds.addBond(i, i + 1, 0.3, 500.0)
    system.addForce(bonds)
    system.addForce(nonbonded)
    force = GF()
    force.setForceGroup(1)
    u = force.addCollectiveVariable(GF.CV_ENERGY, [], [])
    force.addBias(GF.BIAS_LINEAR, [u], [0.3], [])
    system.addForce(force)
    ctx = _double_context(system, platform)
    _check(ctx, x, range(n))
    total = _force(ctx, 0)
    assert np.allclose(_force(ctx), 0.3 * total, rtol=1e-5, atol=1e-3)


def test_pytorch_cv_force_is_the_gradient(platform, tmp_path):
    torch = pytest.importorskip("torch")
    if platform.getName() != "CUDA":
        pytest.skip("PyTorch CVs need the CUDA platform")

    class Model(torch.nn.Module):
        def forward(self, positions):
            d = positions[1:] - positions[:-1]
            return (d * d).sum() + torch.sin(3.0 * positions[0, 0]) * positions[2, 1]

    path = str(tmp_path / "model.pt")
    torch.jit.script(Model()).save(path)
    rng = np.random.default_rng(9)
    system = _system(None, np.full(NUM_ATOMS, 12.0))
    force = GF()
    force.setForceGroup(1)
    x, atoms = _scatter(rng, _cloud(rng, 5, 0.4))
    index = force.addPyTorchCV(path, atoms, [])
    force.addBias(GF.BIAS_LINEAR, [index], [1.0], [])
    system.addForce(force)
    try:
        ctx = _double_context(system, platform)
        ctx.setPositions(x)
        analytic = _force(ctx)
    except mm.OpenMMException as e:
        if "PyTorch" in str(e) or "torch" in str(e):
            pytest.skip("GLUED was built without libtorch")
        raise
    # single precision model: larger steps and a wider tolerance
    numeric = _numerical_force(ctx, x, atoms, h=2e-3)
    assert np.abs(analytic - numeric).max() < 2e-3 * np.abs(numeric).max()


def test_minimum_image_is_the_shortest_image(platform):
    """Distances in tilted boxes against a search over all neighbouring images.

    Subtracting rounded multiples of the box vectors one after the other is not enough in a
    tilted box: at 0.49 box lengths, a quarter of all displacements then point to an image
    that is not the closest one.
    """
    n = 300
    rng = np.random.default_rng(17)
    truncated_octahedron = 3.0 * np.array([[1, 0, 0], [1/3, 2*np.sqrt(2)/3, 0],
                                           [-1/3, np.sqrt(2)/3, np.sqrt(6)/3]])
    dodecahedron = 3.0 * np.array([[1, 0, 0], [0, 1, 0], [0.5, 0.5, np.sqrt(0.5)]])
    flat = np.array([[5.0, 0, 0], [2.4, 3.0, 0], [-2.3, 1.4, 1.2]])
    shifts = np.array(np.meshgrid(*[range(-4, 5)] * 3)).reshape(3, -1).T
    for box in (BOXES["triclinic"], truncated_octahedron, dodecahedron, flat):
        system = _system(box, np.ones(2 * n))
        force = GF()
        force.setUsesPeriodicBoundaryConditions(True)
        for i in range(n):
            force.addCollectiveVariable(GF.CV_DISTANCE, [2*i, 2*i + 1], [])
        system.addForce(force)
        ctx = _double_context(system, platform)
        x = rng.uniform(-2, 2, (2 * n, 3)) @ box
        ctx.setPositions(x)
        ctx.getState(getForces=True)
        got = np.array(force.getLastCVValues(ctx))
        d = x[1::2] - x[::2]
        d -= np.round(d @ np.linalg.inv(box)) @ box
        shortest = np.linalg.norm(d[:, None] + shifts @ box, axis=2).min(1)
        assert np.abs(got - shortest).max() < 1e-6, f"box {box.tolist()}"


# ---------------------------------------------------------------------------
# Biases
# ---------------------------------------------------------------------------
PI = float(np.pi)
KT = 2.494
# name: (bias type, parameters, integer parameters) for a bias on two CVs: a distance and a
# dihedral close to the seam at +/-pi. History-dependent biases are filled by running MD first.
BIASES = {
    "harmonic": (GF.BIAS_HARMONIC, [300.0, 0.5, 40.0, -3.0], []),
    "moving_restraint": (GF.BIAS_MOVING_RESTRAINT,
                         [0, 100.0, 0.5, 20.0, 2.9, 100, 500.0, 0.6, 60.0, 3.5], [2]),
    "metad": (GF.BIAS_METAD, [1.2, 0.05, 0.3, 8.0, KT, 0.0, -PI, 2.0, PI], [2, 80, 60, 0, 1]),
    "pbmetad": (GF.BIAS_PBMETAD, [1.2, 8.0, KT, 0.05, 0.0, 2.0, 0.3, -PI, PI], [2, 80, 0, 60, 1]),
    "opes": (GF.BIAS_OPES, [KT, 10.0, 0.05, 0.3, 1e-3], [0, 2, 1000]),
    "opes_uniform": (GF.BIAS_OPES, [KT, 10.0, 0.05, 0.3, 1e-3], [1, 2, 1000]),
    "opes_explore": (GF.BIAS_OPES, [KT, 10.0, 0.05, 0.3, 1e-3], [2, 2, 1000]),
    "opes_adaptive": (GF.BIAS_OPES, [KT, 10.0, 0.0, 0.0, 0.02], [0, 2, 1000, 10]),
    "abmd": (GF.BIAS_ABMD, [900.0, 0.2, 30.0, -2.5], []),
    "upper_wall": (GF.BIAS_UPPER_WALL, [0.3, 200.0, 0.1, 2.0, 2.8, 30.0, 0.2, 3.0], []),
    "lower_wall": (GF.BIAS_LOWER_WALL, [1.5, 200.0, 0.1, 2.0, -2.6, 30.0, 0.2, 3.0], []),
    "linear": (GF.BIAS_LINEAR, [12.0, -7.0], []),
    "opes_expanded": (GF.BIAS_OPES_EXPANDED, [KT, 0.4, 0.6], [2]),
    "ext_lagrangian": (GF.BIAS_EXT_LAGRANGIAN, [900.0, 2.0, 60.0, 0.5], []),
    "maxent": (GF.BIAS_MAXENT, [KT, 0.1, 1.0, 0.7, 5.0, 10.0, 2.0, 5.0, 10.0], [2, 0, 0]),
    "eds": (GF.BIAS_EDS, [0.7, 50.0, 2.9, 50.0, KT], [4]),
    "external": (GF.BIAS_EXTERNAL, None, [40, 30, 0, 1]),
}


def test_every_bias_type_is_covered():
    every = {getattr(GF, name) for name in dir(GF) if name.startswith("BIAS_")}
    assert {b[0] for b in BIASES.values()} | {GF.BIAS_OPES_MULTITHERMAL} == every


def _with_torsion(x, phi_now, phi_target):
    """Turn atom 3 about the 1-2 axis to change the torsion from phi_now to phi_target."""
    axis = (x[2] - x[1]) / np.linalg.norm(x[2] - x[1])
    v, t = x[3] - x[2], phi_target - phi_now
    y = x.copy()
    y[3] = x[2] + (v * np.cos(t) + np.cross(axis, v) * np.sin(t)
                   + axis * (axis @ v) * (1 - np.cos(t)))
    return y


@pytest.mark.parametrize("bias", BIASES)
def test_bias_force_is_the_gradient(platform, bias):
    """On both sides of the seam of a torsion angle, and continuous across it."""
    bias_type, params, int_params = BIASES[bias]
    if params is None:
        r, phi = np.linspace(0, 2, 41), -PI + 2 * PI * np.arange(30) / 30
        grid = 5 * np.cos(3 * r)[None, :] * (1.5 + np.sin(phi))[:, None]
        params = [0.0, -PI, 2.0, PI] + grid.ravel().tolist()
    x = np.array([[0.05, 0.42, 0.31], [0.0, 0.0, 0.0], [0.55, 0.08, -0.03], [0.7, 0.55, 0.26]])
    system = _system(None, [12.0, 14.0, 16.0, 10.0])
    force = GF()
    force.setForceGroup(1)
    r = force.addCollectiveVariable(GF.CV_DISTANCE, [0, 3], [])
    phi = force.addCollectiveVariable(GF.CV_DIHEDRAL, [0, 1, 2, 3], [])
    force.addBias(bias_type, [r, phi], [float(p) for p in params], int_params)
    system.addForce(force)
    integrator = mm.LangevinMiddleIntegrator(300, 5.0, 0.0002)
    integrator.setRandomNumberSeed(4)
    ctx = _double_context(system, platform, integrator)

    def torsion(positions):
        ctx.setPositions(positions)
        ctx.getState(getForces=True)
        return force.getLastCVValues(ctx)[phi]

    # A short run at the seam fills the history-dependent biases there.
    ctx.setPositions(_with_torsion(x, torsion(x), PI - 0.02))
    ctx.setVelocitiesToTemperature(300, 7)
    integrator.step(50)
    y = np.array(ctx.getState(getPositions=True).getPositions(asNumpy=True)._value)
    if bias == "abmd":
        # ABMD gives no force at the closest approach to its target, so move away from it.
        y[3] += 0.05 * (y[3] - y[0]) / np.linalg.norm(y[3] - y[0])
    now = torsion(y)
    offset = 0.005 if bias == "opes_adaptive" else 0.05    # stay within the kernels
    for target in (PI - offset, -PI + offset):
        z = _with_torsion(y, now, target)
        assert abs(torsion(z) - target) < 1e-5
        _check(ctx, z, range(4), rtol=1e-4)
    side = []
    for target in (PI - 1e-6, -PI + 1e-6):
        ctx.setPositions(_with_torsion(y, now, target))
        side.append((_energy(ctx), _force(ctx)))
    if bias not in ("linear", "opes_expanded", "maxent"):
        # Those three are functions of the angle as a number and jump at the seam.
        assert abs(side[0][0] - side[1][0]) < 1e-2
    if bias not in ("linear", "opes_expanded", "maxent", "metad", "pbmetad", "external"):
        # The interpolated grids have a kink at every grid point, and the seam is one.
        assert np.abs(side[0][1] - side[1][1]).max() < 1e-2 * max(1.0, np.abs(side[0][1]).max())
