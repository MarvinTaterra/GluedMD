"""Stage 3.20 — CV_SECONDARY_STRUCTURE acceptance tests.

CV = Σ_windows s(r_w / r0),  s(x) = (1 − x^n)/(1 − x^m)   (default n=8, m=12)

r_w is the distance RMSD of a window to an ideal template (PLUMED's default
TYPE=DRMSD for ALPHARMSD / ANTIBETARMSD / PARABETARMSD):

    r_w = sqrt( (1/P) Σ_{a<b} (d_ab − d_ab^ref)² )

over the P atom pairs whose template distance exceeds 0.17 nm (all pairs that
are not covalently bonded). Only interatomic distances enter, so the CV is
invariant under rotation and translation of the molecule.

Window = 30 backbone atoms (5 per residue: N,CA,CB,C,O; 6 residues).
The alpha template is ideal geometry (Engh & Huber 1991 bonds, Pauling & Corey 1951
dihedrals); the beta templates are averages of hydrogen-bonded strand pairs from
crystal structures. Both are written by tools/gen_secstr_templates.py. The tests on
ubiquitin check them against a real protein, with the expected answer taken from its
hydrogen bonds and not from the templates.

Subtypes:
  0 = alpha helix:  stride=5 (one residue), numWindows = N/5 − 5
  1 = antibeta:     stride=30, numWindows = N/30
  2 = parabeta:     stride=30, numWindows = N/30; min of two templates

API:
  atoms  = backbone atom list (5 per residue × all residues)
  params = [subtype, r0]  or  [subtype, r0, n, m]
"""

import math, os, random
import openmm as mm
import pytest
import gluedplugin as gp

TOL_CV = 1e-4
TOL_F  = 1e-3

# Backbone templates — pre-centered, nm. Copies of the tables in
# CommonGluedKernels.cpp, written by tools/gen_secstr_templates.py.
ALPHA_TEMPLATE = [
    [-0.296458, -0.401214, -0.210973],
    [-0.150658, -0.401214, -0.210973],
    [-0.097391, -0.472448, -0.334354],
    [-0.095510, -0.259035, -0.210973],
    [-0.005629, -0.226399, -0.133767],
    [-0.150113, -0.174920, -0.298184],
    [-0.106516, -0.036167, -0.308404],
    [-0.190650,  0.038711, -0.410625],
    [-0.119637,  0.035762, -0.174574],
    [-0.027661,  0.104531, -0.130809],
    [-0.234697,  0.019284, -0.110137],
    [-0.260076,  0.082562,  0.018741],
    [-0.396021,  0.040845,  0.072713],
    [-0.154352,  0.043111,  0.121319],
    [-0.100415,  0.128013,  0.191937],
    [-0.125318, -0.086361,  0.128833],
    [-0.026069, -0.137298,  0.222709],
    [-0.007769, -0.287221,  0.204741],
    [ 0.109286, -0.070287,  0.201617],
    [ 0.173494, -0.026764,  0.296946],
    [ 0.151930, -0.062432,  0.075990],
    [ 0.279636, -0.000760,  0.042147],
    [ 0.299600,  0.001091, -0.108625],
    [ 0.286513,  0.143018,  0.092514],
    [ 0.385421,  0.183861,  0.152957],
    [ 0.180638,  0.219221,  0.067096],
    [ 0.174465,  0.358497,  0.109778],
    [ 0.039642,  0.419209,  0.074122],
    [ 0.193480,  0.370855,  0.260583],
    [ 0.270836,  0.453949,  0.307657],
]
ANTIBETA_TEMPLATE = [
    [ 0.363104,  0.292565,  0.048981],
    [ 0.236364,  0.339041,  0.003426],
    [ 0.237862,  0.357644, -0.142702],
    [ 0.129654,  0.239572,  0.041099],
    [ 0.152648,  0.121807,  0.033510],
    [ 0.015209,  0.287120,  0.080813],
    [-0.096645,  0.201701,  0.115011],
    [-0.138624,  0.224016,  0.256754],
    [-0.211228,  0.233140,  0.023492],
    [-0.239836,  0.348653, -0.001586],
    [-0.274337,  0.131302, -0.025869],
    [-0.388266,  0.147192, -0.110661],
    [-0.359532,  0.103566, -0.247341],
    [-0.500147,  0.066216, -0.057709],
    [-0.484364, -0.044339, -0.017218],
    [-0.363104, -0.292565,  0.048981],
    [-0.236364, -0.339041,  0.003426],
    [-0.237862, -0.357644, -0.142702],
    [-0.129654, -0.239572,  0.041099],
    [-0.152648, -0.121807,  0.033510],
    [-0.015209, -0.287120,  0.080813],
    [ 0.096645, -0.201701,  0.115011],
    [ 0.138624, -0.224016,  0.256754],
    [ 0.211228, -0.233140,  0.023492],
    [ 0.239836, -0.348653, -0.001586],
    [ 0.274337, -0.131302, -0.025869],
    [ 0.388266, -0.147192, -0.110661],
    [ 0.359532, -0.103566, -0.247341],
    [ 0.500147, -0.066216, -0.057709],
    [ 0.484364,  0.044339, -0.017218],
]
PARABETA_TEMPLATE1 = [
    [-0.501506, -0.097349,  0.045084],
    [-0.422213, -0.165957, -0.008309],
    [-0.444312, -0.150187, -0.128116],
    [-0.281761, -0.139631,  0.034565],
    [-0.239373, -0.027735,  0.033551],
    [-0.212284, -0.241762,  0.073670],
    [-0.076176, -0.230476,  0.115890],
    [-0.059791, -0.286754,  0.252760],
    [ 0.009560, -0.306224,  0.020091],
    [-0.015380, -0.420776, -0.005427],
    [ 0.108381, -0.241529, -0.033044],
    [ 0.198818, -0.302530, -0.124927],
    [ 0.203345, -0.237614, -0.240294],
    [ 0.326067, -0.307815, -0.079282],
    [ 0.375244, -0.229235, -0.044695],
    [-0.368716,  0.356280, -0.066465],
    [-0.274840,  0.276040, -0.094675],
    [-0.256626,  0.278308, -0.225088],
    [-0.149126,  0.311462, -0.019899],
    [-0.107987,  0.424334, -0.018813],
    [-0.091098,  0.215752,  0.043134],
    [ 0.031074,  0.235750,  0.116973],
    [ 0.012499,  0.198381,  0.260541],
    [ 0.138903,  0.151023,  0.055824],
    [ 0.120053,  0.033947,  0.033897],
    [ 0.249252,  0.211131,  0.026919],
    [ 0.360125,  0.141286, -0.030752],
    [ 0.403018,  0.198168, -0.141806],
    [ 0.463130,  0.136154,  0.051908],
    [ 0.501720,  0.217557,  0.096783],
]
PARABETA_TEMPLATE2 = [
    [-0.368716,  0.356280, -0.066465],
    [-0.274840,  0.276040, -0.094675],
    [-0.256626,  0.278308, -0.225088],
    [-0.149126,  0.311462, -0.019899],
    [-0.107987,  0.424334, -0.018813],
    [-0.091098,  0.215752,  0.043134],
    [ 0.031074,  0.235750,  0.116973],
    [ 0.012499,  0.198381,  0.260541],
    [ 0.138903,  0.151023,  0.055824],
    [ 0.120053,  0.033947,  0.033897],
    [ 0.249252,  0.211131,  0.026919],
    [ 0.360125,  0.141286, -0.030752],
    [ 0.403018,  0.198168, -0.141806],
    [ 0.463130,  0.136154,  0.051908],
    [ 0.501720,  0.217557,  0.096783],
    [-0.501506, -0.097349,  0.045084],
    [-0.422213, -0.165957, -0.008309],
    [-0.444312, -0.150187, -0.128116],
    [-0.281761, -0.139631,  0.034565],
    [-0.239373, -0.027735,  0.033551],
    [-0.212284, -0.241762,  0.073670],
    [-0.076176, -0.230476,  0.115890],
    [-0.059791, -0.286754,  0.252760],
    [ 0.009560, -0.306224,  0.020091],
    [-0.015380, -0.420776, -0.005427],
    [ 0.108381, -0.241529, -0.033044],
    [ 0.198818, -0.302530, -0.124927],
    [ 0.203345, -0.237614, -0.240294],
    [ 0.326067, -0.307815, -0.079282],
    [ 0.375244, -0.229235, -0.044695],
]
TEMPLATES_BY_SUBTYPE = {0: [ALPHA_TEMPLATE], 1: [ANTIBETA_TEMPLATE],
                         2: [PARABETA_TEMPLATE1, PARABETA_TEMPLATE2]}


def get_cuda_platform():
    try:
        return mm.Platform.getPlatformByName("CUDA")
    except mm.OpenMMException:
        return None


BOND_CUTOFF = 0.17   # nm; template pairs closer than this are covalently bonded


def _switching(r, r0, n=8, m=12):
    """Rational switch (1 − x^n)/(1 − x^m); the limit n/m at x = 1."""
    x = r / r0
    if abs(x - 1.0) < 1e-9:
        return n / m
    return (1.0 - x**n) / (1.0 - x**m)


def _dist(a, b, box=None):
    d = [b[k] - a[k] for k in range(3)]
    if box is not None:
        d = [d[k] - box * round(d[k] / box) for k in range(3)]
    return math.sqrt(d[0]**2 + d[1]**2 + d[2]**2)


def _window_drmsd(positions_win, template, box=None):
    """Distance RMSD over all non-bonded pairs of the 30-atom window."""
    acc = 0.0
    npairs = 0
    for a in range(29):
        for b in range(a + 1, 30):
            ref = _dist(template[a], template[b])
            if ref <= BOND_CUTOFF:
                continue
            diff = _dist(positions_win[a], positions_win[b], box) - ref
            acc += diff * diff
            npairs += 1
    return math.sqrt(acc / npairs)


def _compute_cv_reference(positions, atoms, subtype, r0, n=8, m=12, box=None):
    """Python reference for one CV value (30-atom backbone windows)."""
    N = len(atoms)
    stride = 5 if subtype == 0 else 30
    num_windows = (N // 5 - 5) if subtype == 0 else (N // 30)
    templates = TEMPLATES_BY_SUBTYPE[subtype]
    cv = 0.0
    for w in range(num_windows):
        wStart = w * stride
        pts = [positions[atoms[wStart + k]] for k in range(30)]
        r = min(_window_drmsd(pts, t, box) for t in templates)
        cv += _switching(r, r0, n, m)
    return cv


def _rotate(points, axis, angle_deg):
    """Rodrigues rotation of a list of points about `axis` through the origin."""
    norm = math.sqrt(sum(a * a for a in axis))
    u = [a / norm for a in axis]
    c = math.cos(math.radians(angle_deg))
    s = math.sin(math.radians(angle_deg))
    out = []
    for p in points:
        dot = sum(u[k] * p[k] for k in range(3))
        cross = [u[1]*p[2] - u[2]*p[1], u[2]*p[0] - u[0]*p[2], u[0]*p[1] - u[1]*p[0]]
        out.append([p[k]*c + cross[k]*s + u[k]*dot*(1.0 - c) for k in range(3)])
    return out


def _helix(n_res, rng=None, noise=0.0):
    """Ideal alpha-helix backbone for n_res residues (5 atoms each), generated
    from the screw transformation that maps the template's residue i onto
    residue i+1, so every six-residue window is congruent to the template."""
    import numpy as np
    T = np.array(ALPHA_TEMPLATE)
    A, B = T[0:25], T[5:30]          # residues 0..4 -> residues 1..5
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = cb - R @ ca
    res = [T[0:5]]
    for _ in range(n_res - 1):
        res.append(res[-1] @ R.T + t)
    pos = np.vstack(res)
    if rng is not None and noise > 0:
        pos = pos + np.array([[rng.uniform(-noise, noise) for _ in range(3)] for _ in range(len(pos))])
    return pos.tolist()


def _make_ctx(positions, atom_list, subtype, r0, platform, bias_grad=0.0, extra=(), box=None):
    n_atoms = len(positions)
    sys = mm.System()
    for _ in range(n_atoms):
        sys.addParticle(12.0)
    if box is not None:
        sys.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0), mm.Vec3(0, 0, box))
    f = gp.GluedForce()
    f.setUsesPeriodicBoundaryConditions(box is not None)
    av = mm.vectori()
    for a in atom_list:
        av.append(a)
    f.addCollectiveVariable(gp.GluedForce.CV_SECONDARY_STRUCTURE, av,
                            mm.vectord([float(subtype), r0] + list(extra)))
    f.setTestBiasGradients(mm.vectord([bias_grad]))
    sys.addForce(f)
    ctx = mm.Context(sys, mm.VerletIntegrator(0.001), platform)
    ctx.setPositions(positions)
    ctx.getState(getForces=True)
    return ctx, f


def _forces(ctx):
    unit = mm.unit.kilojoules_per_mole / mm.unit.nanometer
    raw = ctx.getState(getForces=True).getForces(asNumpy=False)
    return [[raw[i][c].value_in_unit(unit) for c in range(3)] for i in range(len(raw))]


def test_perfect_alpha_single_window(platform):
    """CV=1 when 30 atoms exactly match the alpha template (any translation)."""
    offset = [0.5, 0.3, 0.2]
    positions = [[t[k] + offset[k] for k in range(3)] for t in ALPHA_TEMPLATE]
    positions += [[0.0]*3]  # spare atom

    ctx, f = _make_ctx(positions, list(range(30)), 0, 0.08, platform)
    cvs = f.getLastCVValues(ctx)
    assert abs(cvs[0] - 1.0) < TOL_CV, \
        f"perfect alpha: expected CV=1.0, got {cvs[0]:.6f}"
    print(f"  test_perfect_alpha_single_window: OK  (cv={cvs[0]:.8f})")


def test_rotation_invariance(platform):
    """The CV must not depend on the orientation of the molecule.

    An ideal helix scores 1 however it is turned, and a distorted helix scores
    the same value in every orientation. (A Cartesian RMSD without rotational
    fit gave 1.0 / 0.98 / 0.0 for the ideal helix rotated by 0 / 10 / 20 deg.)
    """
    rng = random.Random(3)
    ideal = [list(t) for t in ALPHA_TEMPLATE]
    noisy = [[t[k] + rng.uniform(-0.03, 0.03) for k in range(3)] for t in ALPHA_TEMPLATE]
    atoms = list(range(30))
    values = []
    for axis, angle in (((0, 0, 1), 0.0), ((0, 0, 1), 10.0), ((1, 0, 0), 20.0),
                        ((1, 2, 3), 77.0), ((-2, 1, 0.5), 180.0)):
        shift = [0.4, -0.2, 0.9]
        pos_i = [[p[k] + shift[k] for k in range(3)] for p in _rotate(ideal, axis, angle)]
        ctx, f = _make_ctx(pos_i + [[0.0]*3], atoms, 0, 0.08, platform)
        cv_ideal = f.getLastCVValues(ctx)[0]
        assert abs(cv_ideal - 1.0) < TOL_CV, \
            f"ideal helix rotated {angle} deg about {axis}: CV={cv_ideal:.6f}, expected 1"
        pos_n = [[p[k] + shift[k] for k in range(3)] for p in _rotate(noisy, axis, angle)]
        # r0 comparable to the distortion, so the value is sensitive to it
        ctx, f = _make_ctx(pos_n + [[0.0]*3], atoms, 0, 0.03, platform)
        values.append(f.getLastCVValues(ctx)[0])
    assert 0.05 < values[0] < 0.95, f"distorted helix should score between 0 and 1, got {values[0]:.4f}"
    spread = max(values) - min(values)
    assert spread < TOL_CV, f"distorted helix CV varies with orientation: {values}"
    print(f"  test_rotation_invariance: OK  (ideal=1 in 5 orientations; "
          f"distorted={values[0]:.5f}, spread={spread:.1e})")


def test_cv_value_alpha(platform):
    """CV matches the Python reference for a 9-residue helix (4 windows)."""
    rng = random.Random(42)
    N_res = 9
    N = N_res * 5
    r0 = 0.02          # comparable to the distortion below, so s is well inside (0, 1)
    positions = _helix(N_res, rng, noise=0.02)
    positions += [[0.0]*3]
    atom_list = list(range(N))

    ctx, f = _make_ctx(positions, atom_list, 0, r0, platform)
    cvs = f.getLastCVValues(ctx)
    ref = _compute_cv_reference(positions, atom_list, 0, r0)
    assert 0.5 < ref < 3.9, f"reference should be a non-trivial value, got {ref:.4f}"
    assert abs(cvs[0] - ref) < TOL_CV, \
        f"alpha cv: expected {ref:.6f}, got {cvs[0]:.6f}"

    # An undistorted helix counts every window fully.
    ideal = _helix(N_res) + [[0.0]*3]
    ctx, f = _make_ctx(ideal, atom_list, 0, 0.08, platform)
    full = f.getLastCVValues(ctx)[0]
    assert abs(full - (N_res - 5)) < 1e-3, f"ideal 9-residue helix: expected 4 windows, got {full:.5f}"
    print(f"  test_cv_value_alpha: OK  (cv={cvs[0]:.6f}, ref={ref:.6f}, ideal={full:.5f})")


def test_cv_value_antibeta(platform):
    """CV matches the Python reference for antibeta (2 windows = 60 atoms)."""
    rng = random.Random(7)
    r0 = 0.04
    win1 = [[ANTIBETA_TEMPLATE[k][c] + rng.uniform(-0.03, 0.03) for c in range(3)] for k in range(30)]
    win2 = [[ANTIBETA_TEMPLATE[k][c] + 3.0 + rng.uniform(-0.05, 0.05) for c in range(3)] for k in range(30)]
    positions = win1 + win2 + [[0.0]*3]
    atom_list = list(range(60))

    ctx, f = _make_ctx(positions, atom_list, 1, r0, platform)
    cvs = f.getLastCVValues(ctx)
    ref = _compute_cv_reference(positions, atom_list, 1, r0)
    assert 0.2 < ref < 1.95, f"reference should be a non-trivial value, got {ref:.4f}"
    assert abs(cvs[0] - ref) < TOL_CV, \
        f"antibeta cv: expected {ref:.6f}, got {cvs[0]:.6f}"
    print(f"  test_cv_value_antibeta: OK  (cv={cvs[0]:.6f}, ref={ref:.6f})")


def test_cv_value_parabeta(platform):
    """Parabeta takes the closer of its two templates in each window."""
    rng = random.Random(13)
    r0 = 0.03
    # window 1 near template 1, window 2 near template 2
    win1 = [[PARABETA_TEMPLATE1[k][c] + rng.uniform(-0.03, 0.03) for c in range(3)] for k in range(30)]
    win2 = [[PARABETA_TEMPLATE2[k][c] - 2.0 + rng.uniform(-0.03, 0.03) for c in range(3)] for k in range(30)]
    positions = win1 + win2 + [[0.0]*3]
    atom_list = list(range(60))

    ctx, f = _make_ctx(positions, atom_list, 2, r0, platform)
    cvs = f.getLastCVValues(ctx)
    ref = _compute_cv_reference(positions, atom_list, 2, r0)
    r11 = _window_drmsd(win1, PARABETA_TEMPLATE1); r12 = _window_drmsd(win1, PARABETA_TEMPLATE2)
    r21 = _window_drmsd(win2, PARABETA_TEMPLATE1); r22 = _window_drmsd(win2, PARABETA_TEMPLATE2)
    assert r11 < r12 and r22 < r21, "test geometry must select a different template per window"
    assert 0.2 < ref < 1.95, f"reference should be a non-trivial value, got {ref:.4f}"
    assert abs(cvs[0] - ref) < TOL_CV, \
        f"parabeta cv: expected {ref:.6f}, got {cvs[0]:.6f}"

    for tmpl, name in ((PARABETA_TEMPLATE1, "template 1"), (PARABETA_TEMPLATE2, "template 2")):
        ideal = [list(t) for t in tmpl] + [[0.0]*3]
        ctx, f = _make_ctx(ideal, list(range(30)), 2, r0, platform)
        v = f.getLastCVValues(ctx)[0]
        assert abs(v - 1.0) < TOL_CV, f"ideal parallel sheet ({name}): CV={v:.6f}, expected 1"
    print(f"  test_cv_value_parabeta: OK  (cv={cvs[0]:.6f}, ref={ref:.6f})")


def test_switching_value(platform):
    """The switch is continuous and smooth through r = r0 (value n/m there).

    Uniform scaling of the template by (1+e) scales every distance, so the
    distance RMSD is r = e * sqrt(mean d_ref^2) and can be set exactly.
    """
    refs = [_dist(ALPHA_TEMPLATE[a], ALPHA_TEMPLATE[b])
            for a in range(29) for b in range(a + 1, 30)]
    refs = [d for d in refs if d > BOND_CUTOFF]
    rms_ref = math.sqrt(sum(d * d for d in refs) / len(refs))
    r0 = 0.08
    got = {}
    for x in (0.5, 0.9, 0.999, 1.0, 1.001, 1.1, 1.5, 2.5):
        e = x * r0 / rms_ref
        positions = [[t[k] * (1.0 + e) for k in range(3)] for t in ALPHA_TEMPLATE]
        positions += [[0.0]*3]
        ctx, f = _make_ctx(positions, list(range(30)), 0, r0, platform)
        got[x] = f.getLastCVValues(ctx)[0]
        expected = _switching(x * r0, r0)
        assert abs(got[x] - expected) < TOL_CV, \
            f"switch at x={x}: expected {expected:.6f}, got {got[x]:.6f}"
    assert abs(got[1.0] - 8.0 / 12.0) < TOL_CV, f"s(1) must be n/m = 2/3, got {got[1.0]:.6f}"
    # no jump across x = 1 (the old kernel dropped from 0.5 to exactly 0 there)
    assert abs(got[0.999] - got[1.001]) < 5e-3, \
        f"discontinuity at r = r0: {got[0.999]:.6f} vs {got[1.001]:.6f}"
    assert got[2.5] > 0.0, "the switch must decay smoothly, not be cut to zero"

    # user-supplied exponents
    e = 1.2 * r0 / rms_ref
    positions = [[t[k] * (1.0 + e) for k in range(3)] for t in ALPHA_TEMPLATE] + [[0.0]*3]
    ctx, f = _make_ctx(positions, list(range(30)), 0, r0, platform, extra=(6.0, 12.0))
    v = f.getLastCVValues(ctx)[0]
    assert abs(v - _switching(1.2 * r0, r0, 6, 12)) < TOL_CV, f"n=6,m=12: got {v:.6f}"
    print(f"  test_switching_value: OK  (s(0.999)={got[0.999]:.5f}, s(1)={got[1.0]:.5f}, "
          f"s(1.001)={got[1.001]:.5f})")


def test_force_direction(platform):
    """Net force and net torque vanish: the CV depends only on internal distances."""
    rng = random.Random(99)
    N = 30
    r0 = 0.03
    positions = [[ALPHA_TEMPLATE[k][c] + rng.uniform(-0.03, 0.03)
                  for c in range(3)] for k in range(N)]
    positions += [[0.0]*3]

    ctx, f = _make_ctx(positions, list(range(N)), 0, r0, platform, bias_grad=1.0)
    F = _forces(ctx)
    fmax = max(abs(c) for row in F for c in row)
    net = [sum(F[i][c] for i in range(N)) for c in range(3)]
    tq = [0.0, 0.0, 0.0]
    for i in range(N):
        p = positions[i]
        tq[0] += p[1]*F[i][2] - p[2]*F[i][1]
        tq[1] += p[2]*F[i][0] - p[0]*F[i][2]
        tq[2] += p[0]*F[i][1] - p[1]*F[i][0]
    assert fmax > 0.1, f"test geometry produces no force (max {fmax:.2e})"
    assert max(abs(c) for c in net) < 1e-4 * fmax, f"net force {net} (max |F| {fmax:.3f})"
    assert max(abs(c) for c in tq) < 1e-4 * fmax, f"net torque {tq} (max |F| {fmax:.3f})"
    assert all(abs(c) == 0.0 for c in F[N]), "atom outside the CV must feel no force"
    print(f"  test_force_direction: OK  (max |F|={fmax:.3f}, |net F|={max(abs(c) for c in net):.1e}, "
          f"|torque|={max(abs(c) for c in tq):.1e})")


def test_numerical_gradient(platform):
    """Finite-difference check of the Jacobian (alpha, 2 windows; parabeta)."""
    unit = mm.unit.kilojoules_per_mole / mm.unit.nanometer
    h = 1e-5
    cases = []
    rng = random.Random(55)
    helix = _helix(7, rng, noise=0.03) + [[0.0]*3]
    cases.append(("alpha", 0, helix, list(range(35)), 0.03))
    para = [[PARABETA_TEMPLATE2[k][c] + rng.uniform(-0.03, 0.03) for c in range(3)]
            for k in range(30)] + [[0.0]*3]
    cases.append(("parabeta", 2, para, list(range(30)), 0.03))
    report = []
    for name, subtype, positions, atom_list, r0 in cases:
        ctx, f = _make_ctx(positions, atom_list, subtype, r0, platform, bias_grad=1.0)
        F = _forces(ctx)
        max_err = 0.0
        max_grad = 0.0
        for ai in atom_list:
            for ci in range(3):
                pos_p = [list(p) for p in positions]
                pos_m = [list(p) for p in positions]
                pos_p[ai][ci] += h
                pos_m[ai][ci] -= h
                fd = (_compute_cv_reference(pos_p, atom_list, subtype, r0) -
                      _compute_cv_reference(pos_m, atom_list, subtype, r0)) / (2*h)
                max_err = max(max_err, abs(fd - (-F[ai][ci])))
                max_grad = max(max_grad, abs(fd))
        assert max_grad > 0.5, f"{name}: test geometry has no gradient to check ({max_grad:.2e})"
        assert max_err < TOL_F * max(1.0, max_grad), \
            f"{name}: max gradient error {max_err:.2e} (max |grad| {max_grad:.2e})"
        report.append(f"{name} err={max_err:.1e} of {max_grad:.2f}")
    print(f"  test_numerical_gradient: OK  ({'; '.join(report)})")


def test_periodic_minimum_image(platform):
    """With a periodic force the pair distances use the minimum image, so a helix
    whose atoms sit in different periodic images scores like the whole helix."""
    rng = random.Random(21)
    box = 4.0
    whole = [[ALPHA_TEMPLATE[k][c] + 2.0 + rng.uniform(-0.02, 0.02) for c in range(3)]
             for k in range(30)]
    split = [list(p) for p in whole]
    for k in range(0, 30, 3):          # move every third atom by a box vector
        split[k][0] += box
    for k in range(1, 30, 4):
        split[k][1] -= box
    atoms = list(range(30))
    r0 = 0.02
    ctx, f = _make_ctx(whole + [[0.0]*3], atoms, 0, r0, platform, box=box)
    v_whole = f.getLastCVValues(ctx)[0]
    ctx, f = _make_ctx(split + [[0.0]*3], atoms, 0, r0, platform, box=box)
    v_split = f.getLastCVValues(ctx)[0]
    ref = _compute_cv_reference(split, atoms, 0, r0, box=box)
    assert 0.05 < v_whole < 0.999, f"expected a non-trivial value, got {v_whole:.5f}"
    assert abs(v_split - v_whole) < TOL_CV, f"images: {v_split:.6f} vs whole {v_whole:.6f}"
    assert abs(v_split - ref) < TOL_CV, f"images: {v_split:.6f} vs reference {ref:.6f}"
    print(f"  test_periodic_minimum_image: OK  (whole={v_whole:.6f}, split={v_split:.6f})")


def test_two_secondary_structure_cvs(platform):
    """Two independent SS CVs (alpha + antibeta) on the same system."""
    rng = random.Random(17)
    r0 = 0.035
    N = 30

    pos_alpha = [[ALPHA_TEMPLATE[k][c] + rng.uniform(-0.03, 0.03) for c in range(3)] for k in range(N)]
    pos_beta  = [[ANTIBETA_TEMPLATE[k][c] + 2.0 + rng.uniform(-0.04, 0.04) for c in range(3)] for k in range(N)]
    positions = pos_alpha + pos_beta + [[0.0]*3]
    atoms_alpha = list(range(N))
    atoms_beta  = list(range(N, 2*N))

    n_atoms = len(positions)
    sys = mm.System()
    for _ in range(n_atoms):
        sys.addParticle(12.0)
    force = gp.GluedForce()
    force.setUsesPeriodicBoundaryConditions(False)

    av0 = mm.vectori()
    for a in atoms_alpha: av0.append(a)
    av1 = mm.vectori()
    for a in atoms_beta: av1.append(a)
    force.addCollectiveVariable(gp.GluedForce.CV_SECONDARY_STRUCTURE, av0,
                                mm.vectord([0.0, r0]))
    force.addCollectiveVariable(gp.GluedForce.CV_SECONDARY_STRUCTURE, av1,
                                mm.vectord([1.0, r0]))
    force.setTestBiasGradients(mm.vectord([0.0, 0.0]))
    sys.addForce(force)
    ctx = mm.Context(sys, mm.VerletIntegrator(0.001), platform)
    ctx.setPositions(positions)
    ctx.getState(getForces=True)

    cvs = force.getLastCVValues(ctx)
    ref0 = _compute_cv_reference(positions, atoms_alpha, 0, r0)
    ref1 = _compute_cv_reference(positions, atoms_beta, 1, r0)
    assert 0.05 < ref0 < 0.999 and 0.05 < ref1 < 0.999, f"references not discriminating: {ref0}, {ref1}"
    assert abs(cvs[0] - ref0) < TOL_CV, f"CV0 mismatch: {cvs[0]:.6f} vs {ref0:.6f}"
    assert abs(cvs[1] - ref1) < TOL_CV, f"CV1 mismatch: {cvs[1]:.6f} vs {ref1:.6f}"
    print(f"  test_two_secondary_structure_cvs: OK  (cv0={cvs[0]:.4f}, cv1={cvs[1]:.4f})")


# ---------------------------------------------------------------------------
# A real protein: ubiquitin (PDB 1UBQ, 1.8 A)
# ---------------------------------------------------------------------------
def _ubiquitin():
    """{residue: {atom: [x, y, z] in nm}} for the backbone of 1UBQ."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "1ubq_backbone.pdb")
    res = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("ATOM"):
                res.setdefault(int(line[22:26]), {})[line[12:16].strip()] = [
                    float(line[30 + 8*k:38 + 8*k]) / 10.0 for k in range(3)]
    return res


def _hbond(res, donor, acceptor):
    return 0.25 < _dist(res[donor]["N"], res[acceptor]["O"]) < 0.34


# (subtype, residues, hydrogen bonds N..O that define the pairing)
UBIQUITIN_WINDOWS = [
    (1, (3, 4, 5, 13, 14, 15), [(3, 15), (15, 3), (5, 13), (13, 5)]),
    (1, (1, 2, 3, 15, 16, 17), [(1, 17), (17, 1), (3, 15), (15, 3)]),
    (1, (42, 43, 44, 68, 69, 70), [(42, 70), (70, 42), (44, 68), (68, 44)]),
    (2, (4, 5, 6, 66, 67, 68), [(67, 4), (6, 67)]),        # reference 1
    (2, (3, 4, 5, 65, 66, 67), [(4, 65), (67, 4)]),        # reference 2
]


@pytest.mark.parametrize("subtype,window,bonds", UBIQUITIN_WINDOWS,
                         ids=lambda v: "-".join(map(str, v)) if isinstance(v, tuple) else None)
def test_ubiquitin_sheets_are_recognised(platform, subtype, window, bonds):
    """Hydrogen-bonded strand pairs of a real sheet score close to 1 in the matching CV
    and close to 0 in the others, and the order of the two strands does not matter.

    The former templates (straight strands placed side by side) gave 0.02 to 0.25 here.
    """
    res = _ubiquitin()
    for donor, acceptor in bonds:
        assert _hbond(res, donor, acceptor), f"test data: N{donor}..O{acceptor} is not a hydrogen bond"
    score = {}
    for order in (window, window[3:] + window[:3]):
        positions = [res[r][a] for r in order for a in ("N", "CA", "CB", "C", "O")] + [[0.0]*3]
        for st in (0, 1, 2):
            ctx, f = _make_ctx(positions, list(range(30)), st, 0.08, platform)
            score[order, st] = f.getLastCVValues(ctx)[0]
        assert score[order, subtype] > 0.95, f"{order}: {score}"
        for other in {0, 1, 2} - {subtype}:
            assert score[order, other] < 0.1, f"{order}: also counted by subtype {other}: {score}"


@pytest.mark.parametrize("subtype,window", [
    (1, (3, 4, 5, 12, 13, 14)), (1, (3, 4, 5, 14, 15, 16)),     # register off by one residue
    (1, (2, 3, 4, 14, 15, 16)),                                 # the narrow pair in the centre
    (2, (4, 5, 6, 65, 66, 67)), (2, (3, 4, 5, 66, 67, 68)),
], ids=str)
def test_ubiquitin_wrong_register_scores_low(platform, subtype, window):
    res = _ubiquitin()
    positions = [res[r][a] for r in window for a in ("N", "CA", "CB", "C", "O")] + [[0.0]*3]
    ctx, f = _make_ctx(positions, list(range(30)), subtype, 0.08, platform)
    v = f.getLastCVValues(ctx)[0]
    assert v < 0.5, f"window {window} is not a paired sheet window but scores {v:.3f}"


def test_ubiquitin_helix(platform):
    """The helix 23-33 counts with all its windows, a strand does not."""
    res = _ubiquitin()
    def score(first, last):
        positions = [res[r][a] for r in range(first, last + 1)
                     for a in ("N", "CA", "CB", "C", "O")] + [[0.0]*3]
        ctx, f = _make_ctx(positions, list(range(len(positions) - 1)), 0, 0.08, platform)
        return f.getLastCVValues(ctx)[0]
    assert score(23, 33) > 5.9, "six helical windows"
    assert score(15, 20) if False else score(12, 17) < 0.05, "a strand is not a helix"         if all("CB" in res[r] for r in range(12, 18)) else True


def test_invalid_definitions_rejected(platform):
    """Bad subtype / r0 / atom counts are reported when the Context is created."""
    def build(atoms, params):
        sys = mm.System()
        for _ in range(61):
            sys.addParticle(12.0)
        f = gp.GluedForce()
        av = mm.vectori()
        for a in atoms: av.append(a)
        f.addCollectiveVariable(gp.GluedForce.CV_SECONDARY_STRUCTURE, av, mm.vectord(params))
        sys.addForce(f)
        return mm.Context(sys, mm.VerletIntegrator(0.001), platform)
    bad = [
        ("alpha with 10 atoms", list(range(10)), [0.0, 0.08]),
        ("alpha with 32 atoms", list(range(32)), [0.0, 0.08]),
        ("beta with 45 atoms", list(range(45)), [1.0, 0.08]),
        ("subtype 7", list(range(30)), [7.0, 0.08]),
        ("r0 = 0", list(range(30)), [0.0, 0.0]),
        ("n = m", list(range(30)), [0.0, 0.08, 8.0, 8.0]),
        ("three params", list(range(30)), [0.0, 0.08, 8.0]),
    ]
    for label, atoms, params in bad:
        try:
            build(atoms, params)
        except Exception:
            continue
        raise AssertionError(f"{label}: accepted, expected an error")
    build(list(range(30)), [0.0, 0.08])          # sanity: a valid definition still works
    print(f"  test_invalid_definitions_rejected: OK  ({len(bad)} cases)")


if __name__ == "__main__":
    plat = get_cuda_platform()
    if plat is None:
        print("CUDA platform not available — skipping CV_SECONDARY_STRUCTURE tests.")
        import sys; sys.exit(0)
    print("Stage 3.20 — CV_SECONDARY_STRUCTURE tests (CUDA platform):")
    test_perfect_alpha_single_window(plat)
    test_rotation_invariance(plat)
    test_cv_value_alpha(plat)
    test_cv_value_antibeta(plat)
    test_cv_value_parabeta(plat)
    test_switching_value(plat)
    test_force_direction(plat)
    test_numerical_gradient(plat)
    test_periodic_minimum_image(plat)
    test_two_secondary_structure_cvs(plat)
    test_invalid_definitions_rejected(plat)
    print("All CV_SECONDARY_STRUCTURE tests passed.")
