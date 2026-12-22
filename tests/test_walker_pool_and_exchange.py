"""
Walker pools and replica exchange, tested against exact results.

* exchange acceptance, velocities, boxes and rejected attempts (harmonic oscillators,
  where every energy difference is known)
* the sampled distributions after many exchanges
* temperature checks of integrators and barostats
* walker pools: merged hills equal the hills of all walkers, adaptive OPES keeps the
  statistics of each walker apart, saving, restoring and tampering
"""
import math

import numpy as np
import pytest
import openmm as mm
from openmm import unit

import glued
import gluedplugin as gp
from MultiGPUManager import BiasStateMerger, MultiWalkerPool
from ReplicaExchange import ReplicaExchange, attempt_exchange, thermostat_temperatures

GF = gp.GluedForce
KB = 8.314462618e-3
K_WELL = 400.0          # kJ/mol/nm^2


class _Dice:
    """random() returns a fixed number; randint() the lower bound."""
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value

    def randint(self, low, high):
        return low


def _replica(platform, temperature, *, window=None, n=3, pressure=None, seed=1, box=3.0,
             step=0.004, integrator=None):
    """n particles in harmonic wells, with an optional GLUED restraint on x of the first."""
    system = mm.System()
    well = mm.CustomExternalForce(f"0.5*{K_WELL}*(x*x+y*y+z*z)")
    for i in range(n):
        system.addParticle(20.0)
        well.addParticle(i, [])
    system.addForce(well)
    system.setDefaultPeriodicBoxVectors([box, 0, 0], [0, box, 0], [0, 0, box])
    force = glued.Force(temperature=temperature)
    cv = force.add_position(0, 0)
    if window is not None:
        force.add_harmonic(cv, *window)
    system.addForce(force)
    if pressure is not None:
        periodic = mm.NonbondedForce()              # makes the System periodic
        periodic.setNonbondedMethod(periodic.CutoffPeriodic)
        for _ in range(n):
            periodic.addParticle(0.0, 1.0, 0.0)
        system.addForce(periodic)
        system.addForce(mm.MonteCarloBarostat(pressure, temperature, 0))
    if integrator is None:
        integrator = mm.LangevinMiddleIntegrator(temperature, 5.0, step)
        integrator.setRandomNumberSeed(seed)
    context = mm.Context(system, integrator, platform, {"Precision": "mixed"})
    context.setPositions(np.random.default_rng(seed).normal(0, 0.05, (n, 3)))
    context.setVelocitiesToTemperature(temperature, seed)
    return context, force


def _snapshot(context):
    state = context.getState(getPositions=True, getVelocities=True)
    return (state.getPositions(asNumpy=True)._value, state.getVelocities(asNumpy=True)._value,
            state.getPeriodicBoxVectors(asNumpy=True)._value)


def _assert_same(a, b, scale=1.0):
    np.testing.assert_allclose(a[0], b[0], atol=1e-6)
    np.testing.assert_allclose(a[1], b[1] * scale, atol=1e-5)
    np.testing.assert_allclose(a[2], b[2], atol=1e-6)


# ---------------------------------------------------------------------------
# One exchange
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("driver", ["function", "ReplicaExchange", "MultiWalkerPool"])
def test_accepted_exchange_moves_everything(platform, driver):
    """Positions and box change places; velocities too, scaled to the new temperature."""
    temperatures = [300.0, 420.0]
    a, fa = _replica(platform, 300.0, seed=1, box=3.0)
    b, fb = _replica(platform, 420.0, seed=2, box=3.4)
    a.setPeriodicBoxVectors([3.0, 0, 0], [0, 3.1, 0], [0, 0, 3.2])
    before_a, before_b = _snapshot(a), _snapshot(b)
    if driver == "function":
        assert attempt_exchange(a, b, 1 / (KB * 300), 1 / (KB * 420), _Dice(0.0))
    elif driver == "ReplicaExchange":
        exchange = ReplicaExchange([(a, fa), (b, fb)], mode="T-REMD", temperatures=temperatures)
        exchange._rng = _Dice(0.0)
        exchange.run(1, 0)
        assert exchange.acceptance_rate == exchange.pair_acceptance_rate(1, 0) == 1.0
    else:
        pool = MultiWalkerPool([[a], [b]], [[fa], [fb]], sync_interval=0, re_mode="T-REMD",
                               temperatures=temperatures, re_interval=5)
        pool._rng = _Dice(0.0)
        pool._attempt_re_swaps()
        pool.close()
        assert pool.re_acceptance_rate == pool.re_pair_acceptance_rate(0, 1) == 1.0
    _assert_same(_snapshot(a), before_b, math.sqrt(300 / 420))
    _assert_same(_snapshot(b), before_a, math.sqrt(420 / 300))


def test_rejected_exchange_restores_both_replicas(platform):
    a, _ = _replica(platform, 300.0, seed=1, window=(5000.0, -0.3), box=3.0)
    b, _ = _replica(platform, 300.0, seed=2, window=(5000.0, 0.3), box=3.4)
    before = _snapshot(a), _snapshot(b)
    beta = 1 / (KB * 300)
    a.setPositions(before[0][0] - [0.2, 0, 0])
    b.setPositions(before[1][0] + [0.2, 0, 0])
    before = _snapshot(a), _snapshot(b)
    assert not attempt_exchange(a, b, beta, beta, _Dice(0.999))
    _assert_same(_snapshot(a), before[0])
    _assert_same(_snapshot(b), before[1])


@pytest.mark.parametrize("pressures, boxes", [
    ((None, None), (3.0, 3.02)), ((100.0, 100.0), (3.0, 3.02)), ((100.0, 350.0), (3.02, 3.0))])
def test_acceptance_probability(platform, pressures, boxes):
    """The attempt is accepted exactly when the random number is below exp(delta)."""
    t = 300.0, 330.0
    windows = (300.0, -0.1), (200.0, 0.15)
    replicas = [_replica(platform, t[i], window=windows[i], pressure=pressures[i],
                         seed=i + 1, box=boxes[i])[0] for i in range(2)]
    x = np.array([[[-0.02, 0.01, 0], [0.03, 0, 0], [0, 0, 0.04]],
                  [[-0.01, 0, 0.01], [0, 0.05, 0.02], [0.03, 0, 0]]])

    def reduced(hamiltonian, configuration):
        k, at = windows[hamiltonian]
        u = 0.5 * K_WELL * (x[configuration] ** 2).sum()
        u += 0.5 * k * (x[configuration][0, 0] - at) ** 2
        if pressures[hamiltonian] is not None:
            u += pressures[hamiltonian] * 0.0602214076 * boxes[configuration] ** 3
        return u / (KB * t[hamiltonian])

    delta = reduced(0, 0) + reduced(1, 1) - reduced(0, 1) - reduced(1, 0)
    probability = math.exp(delta)
    assert 0.02 < probability < 0.98
    for number, accepted in ((probability - 5e-4, True), (probability + 5e-4, False)):
        for i in range(2):
            replicas[i].setPeriodicBoxVectors(*(np.eye(3) * boxes[i]))
            replicas[i].setPositions(x[i])
        assert attempt_exchange(*replicas, 1 / (KB * t[0]), 1 / (KB * t[1]),
                                _Dice(number)) is accepted


# ---------------------------------------------------------------------------
# Many exchanges
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_pool", [False, True])
def test_t_remd_keeps_the_canonical_distributions(platform, use_pool):
    """<U> = 3/2 N kT and <K> = 3/2 N kT in every replica, whatever is exchanged."""
    temperatures = [300.0, 400.0, 520.0]
    n = 20
    replicas = [_replica(platform, t, n=n, seed=i + 1, step=0.002)
                for i, t in enumerate(temperatures)]
    if use_pool:
        pool = MultiWalkerPool([[c] for c, _ in replicas], [[f] for _, f in replicas],
                               sync_interval=0, re_mode="T-REMD", temperatures=temperatures,
                               re_interval=20, seed=5)
        advance = lambda: pool.run(20)                                          # noqa: E731
        rate = lambda: pool.re_acceptance_rate                                  # noqa: E731
    else:
        exchange = ReplicaExchange(replicas, mode="T-REMD", temperatures=temperatures, seed=5)
        advance = lambda: exchange.run(1, 20)                                   # noqa: E731
        rate = lambda: exchange.acceptance_rate                                 # noqa: E731
    for _ in range(50):
        advance()
    u = np.empty((1500, 3))
    kinetic = np.empty((1500, 3))
    for sample in range(len(u)):
        advance()
        for i, (context, _) in enumerate(replicas):
            state = context.getState(getEnergy=True)
            u[sample, i] = state.getPotentialEnergy()._value
            kinetic[sample, i] = state.getKineticEnergy()._value
    expected = 1.5 * n * KB * np.array(temperatures)
    error = 4 * u.reshape(50, 30, 3).mean(1).std(0) / math.sqrt(49)
    assert (np.abs(u.mean(0) - expected) < error + 0.005 * expected).all()
    np.testing.assert_allclose(kinetic.mean(0), expected, rtol=0.03)
    # Exact acceptance: average of min(1, exp(delta)) over the canonical distributions of U,
    # a gamma distribution with shape 3N/2.
    rng = np.random.default_rng(0)
    exact = []
    for low, high in ((0, 1), (1, 2)):
        beta = 1 / (KB * temperatures[low]), 1 / (KB * temperatures[high])
        ui, uj = (rng.gamma(1.5 * n, 1 / b, 200000) for b in beta)
        exact.append(np.minimum(1, np.exp(np.minimum(0, (beta[0] - beta[1]) * (ui - uj)))).mean())
    assert rate() == pytest.approx(np.mean(exact), abs=0.04)


def test_h_reus_acceptance_and_windows(platform):
    kT = KB * 300.0
    windows = [(150.0, -0.1), (150.0, 0.0), (150.0, 0.1)]
    # LangevinMiddle samples positions in a harmonic well correctly at this large step.
    replicas = [_replica(platform, 300.0, window=w, n=1, seed=i + 1, step=0.02)
                for i, w in enumerate(windows)]
    exchange = ReplicaExchange(replicas, kT=kT, seed=3)
    x = []
    for _ in range(2000):
        exchange.run(1, 10)
        x.append([c.getState(getPositions=True).getPositions(asNumpy=True)._value[0, 0]
                  for c, _ in replicas])
    x = np.array(x)
    # Each window: a Gaussian with k = K_WELL + 150 centred at 150 at / k.
    k = K_WELL + 150.0
    centres = np.array([150.0 * at / k for _, at in windows])
    sigma = math.sqrt(kT / k)
    # The limits are five standard errors: 0.03 sigma for a mean, 2% for a width.
    np.testing.assert_allclose(x.mean(0), centres, atol=0.15 * sigma)
    np.testing.assert_allclose(x.std(0), sigma, rtol=0.1)
    rng = np.random.default_rng(0)
    xi, xj = (rng.normal(c, sigma, 200000) for c in centres[:2])
    delta = 150.0 * (windows[1][1] - windows[0][1]) * (xi - xj) / kT
    assert exchange.acceptance_rate == pytest.approx(
        np.minimum(1, np.exp(np.minimum(0, delta))).mean(), abs=0.04)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def _pool(replicas, **options):
    return MultiWalkerPool([[c] for c, _ in replicas], [[f] for _, f in replicas],
                           sync_interval=0, **options)


@pytest.mark.parametrize("build", [ReplicaExchange, _pool])
def test_temperature_mismatches_are_rejected(platform, build):
    key = "mode" if build is ReplicaExchange else "re_mode"
    replicas = [_replica(platform, t, seed=i + 1) for i, t in enumerate((300.0, 330.0))]
    remd = {key: "T-REMD"}
    build(replicas, temperatures=[300.0, 330.0], **remd)
    build(replicas, temperatures=[300.0, 330.0] * unit.kelvin, **remd)
    with pytest.raises(ValueError, match="integrator is set to 330.00 K"):
        build(replicas, temperatures=[300.0, 333.0], **remd)
    with pytest.raises(ValueError, match="Replica 1"):
        build(replicas, kT=KB * 300.0, **{key: "H-REUS"})
    with pytest.raises(ValueError, match="one per replica"):
        build(replicas, temperatures=[300.0], **remd)
    with pytest.raises(ValueError, match="kT"):
        build(replicas, **{key: "H-REUS"})
    with pytest.raises(ValueError, match="mode"):
        build(replicas, kT=1.0, **{key: "REST2"})


@pytest.mark.parametrize("build", [ReplicaExchange, _pool])
def test_barostat_temperature_is_checked(platform, build):
    """A barostat left at 300 K in the 330 K replica samples the wrong volumes."""
    replicas = [_replica(platform, t, pressure=1.0, seed=i + 1)
                for i, t in enumerate((300.0, 330.0))]
    replicas[1][0].setParameter(mm.MonteCarloBarostat.Temperature(), 300.0)
    key = "mode" if build is ReplicaExchange else "re_mode"
    with pytest.raises(ValueError, match="MonteCarloBarostat is set to 300.00 K"):
        build(replicas, temperatures=[300.0, 330.0], **{key: "T-REMD"})


def test_integrators_without_a_temperature_pass(platform):
    context, force = _replica(platform, 300.0, integrator=mm.VerletIntegrator(0.001))
    assert thermostat_temperatures(context) == {}
    ReplicaExchange([(context, force)], kT=1.0)


def test_replica_exchange_arguments(platform):
    a, b = (_replica(platform, 300.0, seed=s) for s in (1, 2))
    with pytest.raises(ValueError, match="scheme"):
        ReplicaExchange([a, b], kT=KB * 300, scheme="neighbour")
    with pytest.raises(ValueError, match="own Context"):
        ReplicaExchange([a, a], kT=KB * 300)
    with pytest.raises(ValueError, match="own Context"):
        MultiWalkerPool([[a[0]], [a[0]]], [[a[1]], [a[1]]], sync_interval=0)
    exchange = ReplicaExchange([a, b], kT=KB * 300 * unit.kilojoules_per_mole)
    exchange.run(np.int64(1), np.int64(2))
    with pytest.raises(ValueError):
        exchange.run(1, -5)


# ---------------------------------------------------------------------------
# Walker pools
# ---------------------------------------------------------------------------

def _walker(platform, x, add_bias, seed, *, barrier=60.0, other_window=None):
    """Double well with minima at x = -1 and 1."""
    system = mm.System()
    system.addParticle(12.0)
    wells = mm.CustomExternalForce(f"{barrier}*(x*x-1)^2+200*(y*y+z*z)")
    wells.addParticle(0, [])
    system.addForce(wells)
    force = glued.Force(temperature=300.0)
    cv = force.add_position(0, 0)
    if other_window is not None:
        force.add_abmd(cv, 1.0, other_window)
    index = add_bias(force, cv)
    system.addForce(force)
    integrator = mm.LangevinMiddleIntegrator(300.0, 5.0, 0.004)
    integrator.setRandomNumberSeed(seed)
    context = mm.Context(system, integrator, platform, {"Precision": "mixed"})
    context.setPositions([[x, 0, 0]])
    context.setVelocitiesToTemperature(300.0, seed)
    return context, force, index


def _metad(force, cv):
    return force.add_metad(cv, 0.1, 1.0, 10, grid_min=-2.0, grid_max=2.0, bins=100)


def _pbmetad(force, cv):
    return force.addBias(GF.BIAS_PBMETAD, [cv], [1.0, 0.0, KB * 300, 0.1, -2.0, 2.0],
                         [10, 100, 0])


def _opes(force, cv):
    return force.add_opes(cv, sigma=0.05, pace=10)


def _adaptive(force, cv):
    return force.add_opes(cv, pace=10, adaptive_sigma_stride=200, sigma_min=1e-4)


def _make_pool(walkers, **options):
    options.setdefault("bias_index", walkers[0][2])
    return MultiWalkerPool([[w[0] for w in walkers]], [[w[1] for w in walkers]], **options)


def _grid(walker, section="metad"):
    state = BiasStateMerger.parse(walker[1].getBiasState(walker[0]), walker[1])
    deposits, grid = state[section][0] if section == "metad" else state[section][0][0]
    return deposits, np.frombuffer(grid, dtype="<f8")


def _bias_at(walker, x):
    """Bias at x; the walker is put back afterwards."""
    context, force, _ = walker
    state = context.getState(getPositions=True, getVelocities=True)
    context.setPositions([[x, 0, 0]])
    context.getState(getEnergy=True)
    value = force.getLastBias(context)
    context.setPositions(state.getPositions())
    context.setVelocities(state.getVelocities())
    return value


@pytest.mark.parametrize("section, add", [("metad", _metad), ("pbmetad", _pbmetad)])
def test_pool_adds_every_hill_once(platform, section, add):
    """Untempered hills do not depend on the bias, so the shared grid must equal the sum of
    the grids that the same deposition points give one by one."""
    walkers = [_walker(platform, x, add, i + 1) for i, x in enumerate((-1.0, 1.0, -1.0))]
    pool = _make_pool(walkers, sync_interval=20)
    for steps in (50, 7, 143, 100):
        pool.run(steps)
    pool.merge()
    grids = [_grid(w, section) for w in walkers]
    # 300 steps, updates before step 10, 20, ..., 290 of each walker
    assert [g[0] for g in grids] == [3 * 29] * 3
    for _, grid in grids[1:]:
        np.testing.assert_array_equal(grid, grids[0][1])
    # Volume of all hills: count * height * sigma * sqrt(2 pi)
    spacing = 4.0 / 100
    assert grids[0][1].sum() * spacing == pytest.approx(
        87 * 0.1 * math.sqrt(2 * math.pi), rel=1e-3)
    pool.merge()                                         # nothing new, nothing added
    assert _grid(walkers[0], section)[0] == 87


def test_pool_shares_an_opes_history(platform):
    walkers = [_walker(platform, x, _opes, i + 1) for i, x in enumerate((-1.0, 1.0))]
    pool = _make_pool(walkers, sync_interval=1)
    pool.run(100)
    blobs = [w[1].getBiasState(w[0]) for w in walkers]
    states = [BiasStateMerger.parse(b, w[1])["opes"][0] for b, w in zip(blobs, walkers)]
    assert states[0] == states[1]
    assert walkers[0][1].getNumOPESDeposits(walkers[0][0], 0) == 2 * 9
    centres = np.frombuffer(states[0][9], dtype="<f8")
    assert centres.min() < -0.5 and centres.max() > 0.5   # kernels of both walkers


@pytest.mark.parametrize("mode", ["metad", "explore"])
def test_adaptive_sigma_is_measured_per_walker(platform, mode):
    """Two walkers in two wells: the variance of all their positions together is that of
    the distance between the wells, 1 nm^2, and used to set the kernel width."""
    def add(force, cv):
        return force.add_opes(cv, pace=50, mode=mode, gamma=5.0)

    def widths(positions, shared):
        walkers = [_walker(platform, x, add, i + 1) for i, x in enumerate(positions)]
        if shared:
            _make_pool(walkers, sync_interval=1).run(1000)
        else:
            for context, _, _ in walkers:
                context.getIntegrator().step(1000)
        return [np.median(f.getKernelSigmas(c, 0)) for c, f, _ in walkers]

    different, same = widths((-1.0, 1.0), True), widths((-1.0, -1.0), True)
    alone = widths((-1.0, 1.0), False)
    # Sharing doubles the number of kernels, which narrows them a little (Silverman).
    assert max(different) < 1.3 * max(same)
    assert 0.5 * min(alone) < min(different) and max(different) < 1.1 * max(alone)


def test_adaptive_warm_up_counts_each_walkers_own_steps(platform):
    walkers = [_walker(platform, x, _adaptive, i + 1) for i, x in enumerate((-1.0, 1.0))]
    pool = _make_pool(walkers, sync_interval=1)
    pool.run(190)
    assert walkers[0][1].getNumOPESDeposits(walkers[0][0], 0) == 0
    pool.run(40)
    samples = [BiasStateMerger.parse(w[1].getBiasState(w[0]), w[1])["opes"][0][2]
               for w in walkers]
    assert samples == [229, 229]                         # one per step, not one per pool step
    assert walkers[0][1].getNumOPESDeposits(walkers[0][0], 0) > 0


@pytest.mark.parametrize("add", [_metad, _opes, _adaptive])
def test_bias_loaded_behind_the_pool_is_refused(platform, add):
    """Hills loaded into the walkers of an existing pool used to be added once per walker."""
    source = _walker(platform, -1.0, add, 9)
    source[0].getIntegrator().step(500)
    blob = source[1].getBiasState(source[0])
    walkers = [_walker(platform, -1.0, add, i + 1) for i in range(2)]
    pool = _make_pool(walkers, sync_interval=10)
    for context, force, _ in walkers:
        force.setBiasState(blob, context)
    with pytest.raises(ValueError, match="set_bias_state"):
        pool.run(10)


@pytest.mark.parametrize("count", [2, 4])
@pytest.mark.parametrize("add", [_metad, _opes, _adaptive])
def test_pool_starts_from_a_saved_bias(platform, add, count):
    source = _walker(platform, -1.0, add, 9)
    source[0].getIntegrator().step(1500)
    blob = source[1].getBiasState(source[0])
    saved = [_bias_at(source, x) for x in (-1.0, -2.0)]
    assert saved[0] - saved[1] > 10                      # the well is filled, x = -2 is not
    walkers = [_walker(platform, -1.0, add, i + 1) for i in range(count)]
    pool = _make_pool(walkers, sync_interval=10)
    pool.set_bias_state(blob)
    for walker in walkers:
        assert [_bias_at(walker, x) for x in (-1.0, -2.0)] == pytest.approx(saved, rel=1e-6)
    pool.run(10)
    after = [_bias_at(w, -1.0) for w in walkers]
    assert max(after) - saved[0] < 1.0 * count + 0.5     # at most one new hill per walker
    assert max(after) == pytest.approx(min(after), rel=1e-6)


@pytest.mark.parametrize("add", [_metad, _opes, _adaptive])
def test_pool_restart_continues_identically(platform, add):
    """get_bias_state/set_bias_state plus positions restore every bias of every walker."""
    def build():
        walkers = [_walker(platform, x, add, i + 1, other_window=w)
                   for i, (x, w) in enumerate(((-1.0, 0.5), (1.0, -0.5)))]
        return walkers, _make_pool(walkers, sync_interval=20)

    walkers, pool = build()
    pool.run(300)
    state = pool.get_bias_state()
    assert len(state) == 2
    checkpoints = [w[0].createCheckpoint() for w in walkers]
    fresh, fresh_pool = build()
    for walker, checkpoint in zip(fresh, checkpoints):
        walker[0].loadCheckpoint(checkpoint)
    fresh_pool.set_bias_state(state)
    assert fresh_pool.get_bias_state() == state
    pool.run(60)
    fresh_pool.run(60)
    for a, b in zip(pool.get_bias_state(), fresh_pool.get_bias_state()):
        np.testing.assert_array_equal(np.frombuffer(a, "u1"), np.frombuffer(b, "u1"))


def test_set_bias_state_arguments(platform):
    walkers = [_walker(platform, x, _metad, i + 1) for i, x in enumerate((-1.0, 1.0))]
    pool = _make_pool(walkers, sync_interval=20)
    pool.run(50)
    unmerged = [w[1].getBiasState(w[0]) for w in walkers]
    with pytest.raises(ValueError, match="different versions"):
        pool.set_bias_state(unmerged)
    with pytest.raises(ValueError, match="one blob per walker"):
        pool.set_bias_state(unmerged[:1])
    other = _walker(platform, -1.0, _opes, 1)
    with pytest.raises(ValueError):
        pool.set_bias_state(other[1].getBiasState(other[0]))
    wider = _walker(platform, -1.0, lambda f, cv: f.add_metad(
        cv, 0.2, 1.0, 10, grid_min=-2.0, grid_max=2.0, bins=100), 1)
    with pytest.raises(ValueError, match="differently"):
        pool.set_bias_state(wider[1].getBiasState(wider[0]))


def test_merge_takes_hills_deposited_outside_the_pool(platform):
    walkers = [_walker(platform, x, _metad, i + 1) for i, x in enumerate((-1.0, 1.0))]
    pool = _make_pool(walkers, sync_interval=1000)
    walkers[1][0].getIntegrator().step(45)
    with pytest.raises(ValueError, match="merge"):
        pool.run(10)
    pool.merge()
    assert [_grid(w)[0] for w in walkers] == [4, 4]
    pool.run(10)


def test_unshared_pool_has_no_common_bias(platform):
    walkers = [_walker(platform, x, _metad, i + 1) for i, x in enumerate((-1.0, 1.0))]
    pool = _make_pool(walkers, sync_interval=0)
    pool.run(45)
    for call in (pool.merge, lambda: pool.set_bias_state(b""),
                 lambda: pool.sync_bias_state_from(0)):
        with pytest.raises(ValueError, match="disabled"):
            call()
    state = pool.get_bias_state()                        # a checkpoint is still possible
    pool.run(45)
    pool.set_bias_state(state)
    assert pool.get_bias_state() == state
