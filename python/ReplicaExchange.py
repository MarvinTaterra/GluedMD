"""
ReplicaExchange: GLUED replica exchange driver.

Supports two modes:

  H-REUS  (Hamiltonian Replica Exchange Umbrella Sampling)
      All replicas run at the same temperature with different bias
      parameters (e.g. different harmonic restraint centres).

  T-REMD  (Temperature Replica Exchange MD)
      Replicas run at different temperatures, usually with the same Hamiltonian:
          re = ReplicaExchange(..., mode="T-REMD",
                                   temperatures=[300, 320, 340, 360])

Both modes apply the same Metropolis criterion to the complete reduced
potentials of all four (replica, configuration) pairs, including every bias
and, under an isotropic barostat, the pressure-volume term. A bias never needs
its own force group for the exchange to be correct.

The criterion requires every replica to sample the temperature the driver
assumes, so the driver checks the integrator, any barostat and any
AndersenThermostat against it before the first exchange.

Usage:
    from ReplicaExchange import ReplicaExchange
    import gluedplugin as gp

    replicas = [(ctx0, f0), (ctx1, f1), (ctx2, f2), (ctx3, f3)]
    kT = gp.GluedForce.kTFromTemperature(300)                 # kJ/mol
    re = ReplicaExchange(replicas, mode="H-REUS", kT=kT)
    re.run(n_cycles=200, steps_per_cycle=500)
    print("acceptance rate:", re.acceptance_rate)
"""

import math
import operator
import random

import numpy as np
import openmm as mm
from openmm import unit


def _total_energy_kJ(ctx):
    """Return total potential energy in kJ/mol."""
    s = ctx.getState(getEnergy=True)
    return s.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)


def _pressure_kJ_per_nm3(ctx):
    """Reference pressure of an isotropic MonteCarloBarostat, or 0 without one."""
    barostats = [f for f in ctx.getSystem().getForces() if "Barostat" in type(f).__name__]
    if not barostats:
        return 0.0
    if len(barostats) != 1 or type(barostats[0]) is not mm.MonteCarloBarostat:
        raise ValueError("replica exchange supports NVT or an isotropic MonteCarloBarostat")
    pressure_bar = ctx.getParameter(mm.MonteCarloBarostat.Pressure())
    return pressure_bar * _BAR_TO_KJ_PER_MOL_NM3


_BAR_TO_KJ_PER_MOL_NM3 = 0.0602214076   # 1 bar = 1e5 J/m^3 = 6.02214076e-2 kJ/mol/nm^3
GAS_CONSTANT_KJ = 8.314462618e-3   # kJ mol⁻¹ K⁻¹


def in_unit(value, target):
    """``value`` as a float; a Quantity is converted to ``target`` first."""
    return float(value.value_in_unit(target) if unit.is_quantity(value) else value)


def thermostat_temperatures(ctx):
    """Temperatures (K) that the parts of a Context work at, as ``{name: kelvin}``.

    Covers the integrator, any Monte Carlo barostat and an AndersenThermostat.
    Integrators without a temperature (Verlet, most CustomIntegrators) are left out.
    """
    found = {}
    integrator = ctx.getIntegrator()
    if hasattr(integrator, "getTemperature"):
        try:
            found["integrator"] = in_unit(integrator.getTemperature(), unit.kelvin)
        except mm.OpenMMException:
            pass       # e.g. a NoseHooverIntegrator without a thermostat for the whole system
    for force in ctx.getSystem().getForces():
        name = type(force).__name__
        if ("Barostat" in name or "Thermostat" in name) and hasattr(type(force), "Temperature"):
            found[name] = float(ctx.getParameter(type(force).Temperature()))
    return found


def check_temperature(ctx, expected, label, tolerance):
    """Raise ValueError if part of ``ctx`` runs at a temperature other than ``expected`` (K)."""
    for part, actual in thermostat_temperatures(ctx).items():
        if abs(actual - expected) > tolerance * expected:
            raise ValueError(
                f"{label}: the {part} is set to {actual:.2f} K but replica exchange assumes "
                f"{expected:.2f} K. The acceptance test would be wrong; make them equal.")


def exchange_betas(contexts, mode, kT, temperatures):
    """Validate the thermodynamic settings of a replica ladder and return β per replica.

    ``mode`` is "H-REUS" (one ``kT``) or "T-REMD" (one temperature per replica).
    """
    if mode == "H-REUS":
        kT = None if kT is None else in_unit(kT, unit.kilojoules_per_mole)
        if kT is None or not math.isfinite(kT) or kT <= 0:
            raise ValueError("H-REUS requires a positive kT")
        expected = [kT / GAS_CONSTANT_KJ] * len(contexts)
        tolerance = 1e-2     # kT is often given with three digits
    elif mode == "T-REMD":
        if temperatures is None or len(temperatures) != len(contexts):
            raise ValueError("T-REMD requires a list of temperatures, one per replica")
        expected = [in_unit(t, unit.kelvin) for t in temperatures]
        if any(not math.isfinite(t) or t <= 0 for t in expected):
            raise ValueError("replica temperatures must be finite and positive")
        tolerance = 1e-3
    else:
        raise ValueError(f"Unknown mode '{mode}'; use 'H-REUS' or 'T-REMD'")
    for i, (ctx, temperature) in enumerate(zip(contexts, expected)):
        check_temperature(ctx, temperature, f"Replica {i}", tolerance)
    return [1.0 / (GAS_CONSTANT_KJ * t) for t in expected]


def _volume_nm3(state):
    box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    return abs(float(np.linalg.det(box)))


def exchange_log_acceptance(ctx_i, ctx_j, state_i, state_j, beta_i, beta_j):
    """Log of the Metropolis acceptance ratio for swapping the configurations of
    replicas i and j.

    ``state_i``/``state_j`` are the replicas' current States (positions,
    energy, box). Each Context evaluates the other's configuration with its own
    Hamiltonian, so replica-specific biases are handled exactly:

        Δ = β_i [U_i(x_i) − U_i(x_j) + p_i (V_i − V_j)]
          + β_j [U_j(x_j) − U_j(x_i) + p_j (V_j − V_i)]

    Both Contexts are restored to their own configuration before returning.
    """
    pressure_i, pressure_j = _pressure_kJ_per_nm3(ctx_i), _pressure_kJ_per_nm3(ctx_j)
    box_i, box_j = state_i.getPeriodicBoxVectors(), state_j.getPeriodicBoxVectors()
    x_i, x_j = state_i.getPositions(), state_j.getPositions()
    volume_i, volume_j = _volume_nm3(state_i), _volume_nm3(state_j)
    e_ii = state_i.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    e_jj = state_j.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    try:
        ctx_i.setPeriodicBoxVectors(*box_j)
        ctx_i.setPositions(x_j)
        e_ij = _total_energy_kJ(ctx_i)
    finally:
        ctx_i.setPeriodicBoxVectors(*box_i)
        ctx_i.setPositions(x_i)
    try:
        ctx_j.setPeriodicBoxVectors(*box_i)
        ctx_j.setPositions(x_i)
        e_ji = _total_energy_kJ(ctx_j)
    finally:
        ctx_j.setPeriodicBoxVectors(*box_j)
        ctx_j.setPositions(x_j)
    delta = (beta_i * (e_ii - e_ij + pressure_i * (volume_i - volume_j))
             + beta_j * (e_jj - e_ji + pressure_j * (volume_j - volume_i)))
    if not math.isfinite(delta):
        raise ValueError("nonfinite replica-exchange reduced potential")
    return delta


def attempt_exchange(ctx_i, ctx_j, beta_i, beta_j, rng):
    """Attempt to swap the configurations of two replicas; return True if accepted.

    ``rng`` is any object with a ``random()`` method returning a number in [0, 1).
    On acceptance the positions, velocities and periodic boxes change places, with
    the velocities rescaled to the temperature of the receiving replica.
    """
    # No enforcePeriodicBox: the unwrapped positions must be restored exactly.
    state_i = ctx_i.getState(getPositions=True, getVelocities=True, getEnergy=True)
    state_j = ctx_j.getState(getPositions=True, getVelocities=True, getEnergy=True)
    delta = exchange_log_acceptance(ctx_i, ctx_j, state_i, state_j, beta_i, beta_j)
    if delta < 0.0 and rng.random() >= math.exp(delta):
        return False
    scale = math.sqrt(beta_j / beta_i)      # sqrt(T_i / T_j)
    for ctx, source, factor in ((ctx_i, state_j, scale), (ctx_j, state_i, 1.0 / scale)):
        # The box travels with the configuration (they differ under NPT).
        ctx.setPeriodicBoxVectors(*source.getPeriodicBoxVectors())
        ctx.setPositions(source.getPositions(asNumpy=True))
        ctx.setVelocities(source.getVelocities(asNumpy=True) * factor)
    return True


class ReplicaExchange:
    """
    Run replica exchange between N OpenMM contexts.

    Parameters
    ----------
    replicas : list of (Context, GluedForce)
        One entry per replica, ordered along the exchange ladder (neighbouring
        replicas are proposed first in the "neighbor" scheme).
    mode : str
        "H-REUS" or "T-REMD".
    kT : float or Quantity
        Thermal energy in kJ/mol. Required for H-REUS; shared by all replicas
        (same temperature).
    temperatures : list of float or Quantity
        Temperatures in K, one per replica. Required for T-REMD.
    bias_force_group : int or None
        Accepted for backward compatibility and ignored: the acceptance test
        always uses the complete potential energy.
    scheme : str
        "neighbor": try adjacent (i, i+1) pairs each cycle (standard).
        "all": try every unique pair each cycle.
    seed : int or None
        RNG seed for reproducibility.

    Raises
    ------
    ValueError
        If the integrator, a barostat or an AndersenThermostat of a replica is
        set to a temperature other than the one given here (0.1 % tolerance for
        ``temperatures``, 1 % for ``kT``).
    """

    def __init__(self, replicas, mode="H-REUS", *,
                 kT=None, temperatures=None,
                 bias_force_group=None,
                 scheme="neighbor", seed=None):
        if not replicas:
            raise ValueError("replicas list must be non-empty")
        if scheme not in ("neighbor", "all"):
            raise ValueError(f"scheme must be 'neighbor' or 'all', got {scheme!r}")
        self._replicas = list(replicas)
        self._n = len(self._replicas)
        if len({id(ctx) for ctx, _ in self._replicas}) != self._n:
            raise ValueError("every replica needs its own Context")
        self._mode = mode.upper()
        self._scheme = scheme
        self._bias_group = bias_force_group
        self._rng = random.Random(seed)
        self._n_attempts = 0
        self._n_accepted  = 0
        # per-pair acceptance counters: key (i,j) i<j
        self._pair_attempts = {}
        self._pair_accepted = {}
        self._betas = exchange_betas([ctx for ctx, _ in self._replicas], self._mode,
                                     kT, temperatures)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self, n_cycles, steps_per_cycle=500):
        """
        Run *n_cycles* of replica exchange.

        Each cycle steps every replica serially by ``steps_per_cycle`` steps,
        then proposes swaps for all selected pairs.
        """
        n_cycles, steps_per_cycle = operator.index(n_cycles), operator.index(steps_per_cycle)
        if n_cycles < 0 or steps_per_cycle < 0:
            raise ValueError("n_cycles and steps_per_cycle must be nonnegative")
        for _ in range(n_cycles):
            self._step_all(steps_per_cycle)
            self._attempt_swaps()

    @property
    def acceptance_rate(self):
        """Overall fraction of accepted swap proposals."""
        if self._n_attempts == 0:
            return 0.0
        return self._n_accepted / self._n_attempts

    def pair_acceptance_rate(self, i, j):
        """Acceptance rate for the (i, j) pair (i < j)."""
        key = (min(i, j), max(i, j))
        n = self._pair_attempts.get(key, 0)
        if n == 0:
            return 0.0
        return self._pair_accepted.get(key, 0) / n

    def sync_bias_state(self, source_idx, target_indices=None):
        """
        Copy the bias state of replica *source_idx* to other replicas.

        Replaces the targets' own bias history: hills they deposited since the
        last copy are discarded. Use this to start all replicas from one bias,
        not to build a bias together; walkers sharing a growing bias need
        :class:`MultiGPUManager.MultiWalkerPool`, which adds every walker's
        hills. Pass ``target_indices=None`` to copy to all other replicas.
        """
        ctx_src, f_src = self._replicas[source_idx]
        blob = f_src.getBiasState(ctx_src)
        if target_indices is None:
            target_indices = [i for i in range(self._n) if i != source_idx]
        for i in target_indices:
            ctx_tgt, f_tgt = self._replicas[i]
            f_tgt.setBiasState(blob, ctx_tgt)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _step_all(self, n_steps):
        for ctx, _ in self._replicas:
            ctx.getIntegrator().step(n_steps)

    def _attempt_swaps(self):
        if self._scheme == "neighbor":
            # Alternating even/odd pass (standard Sugita-Okamoto scheme).
            parity = self._rng.randint(0, 1)
            pairs = [(i, i + 1) for i in range(parity, self._n - 1, 2)]
        else:
            pairs = [(i, j) for i in range(self._n) for j in range(i + 1, self._n)]

        for i, j in pairs:
            self._attempt_swap(i, j)

    def _attempt_swap(self, i, j):
        accepted = attempt_exchange(self._replicas[i][0], self._replicas[j][0],
                                    self._betas[i], self._betas[j], self._rng)
        key = (min(i, j), max(i, j))
        self._n_attempts += 1
        self._pair_attempts[key] = self._pair_attempts.get(key, 0) + 1
        if accepted:
            self._n_accepted += 1
            self._pair_accepted[key] = self._pair_accepted.get(key, 0) + 1
        return accepted
