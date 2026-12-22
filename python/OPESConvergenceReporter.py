"""OPESConvergenceReporter: auto-stop OPES simulations on convergence.

Supports three convergence criteria:

* ``'rct_relative'`` (default): flatness of rct in dimensionless units, for
  every OPES variant. A check passes when
  ``|Δrct| / max(|rct|, |previous rct|, kT) < tol``, where Δrct is the change
  since the previous check.
* ``'neff_rate'``: steady growth of the effective sample size. A quasi-static
  bias collects effective samples at a constant rate; a changing bias or a
  trapped system does not. A check passes when
  ``|late − early| / (late + early) < tol``, where *early* and *late* are the
  effective samples gained in the first and second halves of all deposits seen
  by the reporter: 0 means constant growth, 1 means one half gained nothing.
  tol = 0.2 lets the halves differ by a factor of 1.5. Passing checks must also
  cover the last fifth of the deposits, because the ratio can touch zero by
  chance. Recommended for OPES_METAD_EXPLORE, where rct drifts by design.
* ``'rct_absolute'``: ``|Δrct| < tol`` in kJ/mol between two checks.

Convergence is declared after ``min_consecutive_passes`` consecutive passing
checks. Checking starts once at least ``min_deposits`` OPES kernels have been
deposited, ``min_kernels`` remain after merging and ``min_steps`` steps have
elapsed. Checks with no new deposit
since the previous check are skipped. After convergence is detected, the
simulation runs ``post_convergence_steps`` additional steps before stopping.

What the criteria cannot see
----------------------------
All three inspect only the bias history. A run that never left its first
free-energy basin also has a quiet history, so "converged" means the bias has
stopped changing, not that all states were sampled. Confirm that the CV crossed
back and forth between the states of interest several times. The two rct
criteria compare neighbouring checks, so their tolerance applies per
``check_interval``: rct changes by about 1/N after N checks regardless of
interval length. Use an interval spanning many deposits (100 or more for a
production run).

Typical usage
-------------
::

    from OPESConvergenceReporter import OPESConvergenceReporter

    reporter = OPESConvergenceReporter(
        force, criterion='rct_relative', tol=0.01,
        check_interval=50_000, post_convergence_steps=1_000_000,
        file='convergence.log')
    reporter.run(simulation, max_steps=100_000_000)
    print(f"Converged at step {reporter.converged_at_step}")

For OPES_METAD_EXPLORE (``mode='explore'`` on ``add_opes``), prefer
``criterion='neff_rate'``, because rct is non-stationary by design in EXPLORE::

    reporter = OPESConvergenceReporter(
        force, criterion='neff_rate',
        check_interval=50_000, post_convergence_steps=1_000_000)
"""

import bisect
import math
import sys

# Boltzmann constant in kJ/mol/K (matches GluedForce.kTFromTemperature).
_R_KJ = 8.314462618e-3


class OPESConvergenceReporter:
    """Auto-stop reporter for OPES simulations.

    Parameters
    ----------
    force : GluedForce
        The force containing the OPES bias.
    bias_idx : int
        Index of the OPES bias within the force (default 0).
    criterion : {'rct_relative', 'neff_rate', 'rct_absolute'}
        Convergence signal. See module docstring.
    tol : float or None
        Tolerance. None selects the criterion's default:

          - ``'rct_relative'`` : 0.01 (dimensionless)
          - ``'neff_rate'``    : 0.2 (dimensionless, 0 to 1)
          - ``'rct_absolute'`` : 0.05 kJ/mol
    check_interval : int
        Steps between successive checks; should span many deposits.
    min_consecutive_passes : int
        Consecutive checks below tol required before declaring convergence
        (default 3).
    min_deposits : int
        Minimum OPES kernel deposits before checking starts (default 50).
    min_kernels : int
        Additional minimum number of OPES kernels in the compressed table
        (default 0). Nearby kernels merge, so the table can stay small
        indefinitely: 30 to 80 kernels are typical for one CV.
    min_steps : int
        Minimum step count before checking starts (default 0).
    post_convergence_steps : int
        Steps to run after convergence is detected.
    file : str, file-like, or None
        Log destination (None = stdout).
    verbose : bool
        Print one line per check.
    """

    _DEFAULT_TOL = {'rct_relative': 0.01, 'neff_rate': 0.2, 'rct_absolute': 0.05}
    _VALID_CRITERIA = tuple(_DEFAULT_TOL)
    _NEFF_SPAN = 0.2     # part of the deposits that passing neff_rate checks must cover

    def __init__(self, force, bias_idx=0, *,
                 criterion='rct_relative',
                 tol=None,
                 check_interval=1000,
                 min_consecutive_passes=3,
                 min_deposits=50,
                 min_kernels=0,
                 min_steps=0,
                 post_convergence_steps=50_000,
                 file=None, verbose=True):
        # Initialize attributes that __del__ inspects BEFORE any code that
        # can raise. Otherwise a constructor failure (e.g. invalid criterion)
        # leaves the object partially-built and __del__ raises AttributeError,
        # which Python ignores but prints to stderr.
        self._out = None
        self._file = None

        if not isinstance(check_interval, int) or check_interval <= 0:
            raise ValueError("check_interval must be a positive integer")
        if criterion not in self._VALID_CRITERIA:
            raise ValueError(
                f"criterion must be one of {self._VALID_CRITERIA}, got {criterion!r}")
        if tol is None:
            tol = self._DEFAULT_TOL[criterion]
        if not math.isfinite(tol) or tol < 0:
            raise ValueError("tol must be finite and nonnegative")
        for name, value, lower in (("post_convergence_steps", post_convergence_steps, 0),
                                    ("min_steps", min_steps, 0), ("min_kernels", min_kernels, 0),
                                    ("min_deposits", min_deposits, 0),
                                    ("min_consecutive_passes", min_consecutive_passes, 1)):
            if not isinstance(value, int) or value < lower:
                raise ValueError(f"{name} must be an integer >= {lower}")

        self._force = force
        self._bias_idx = bias_idx
        self._criterion = criterion
        self._tol = tol
        self._interval = check_interval
        self._min_passes = max(1, int(min_consecutive_passes))
        self._min_kernels = max(0, int(min_kernels))
        self._min_deposits = max(0, int(min_deposits))
        self._min_steps = max(0, int(min_steps))
        self._post_steps = post_convergence_steps
        self._verbose = verbose
        self._file = file
        self._out = None

        # Cache kT for the relative-flatness denominator.
        try:
            T = force.getTemperature()
            self._kT = _R_KJ * T if T > 0 else _R_KJ * 300.0
        except Exception:
            self._kT = _R_KJ * 300.0   # safe fallback

        self._prev_rct = None
        self._history = []           # (deposits, neff) at every check with a new deposit
        self._consecutive_passes = 0
        self._first_pass_deposits = None     # deposits at the start of the current streak
        self._converged = False
        self._done = False
        self._converged_at_step = None
        self._last_reported_step = None   # guards against double-reporting one step

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def converged(self):
        """True once the criterion was met ``min_consecutive_passes`` times in a row."""
        return self._converged

    @property
    def done(self):
        """True once post-convergence sampling is also complete."""
        return self._done

    @property
    def converged_at_step(self):
        """Step index at which convergence was first declared, or None."""
        return self._converged_at_step

    def force_converge(self, simulation):
        """Manually mark the run as converged.

        Useful for interactive sessions where the user has decided from
        external evidence (e.g. visual inspection of the FES) that the run
        is good enough. Triggers the post-convergence window normally.
        """
        if not self._converged:
            self._converged = True
            self._converged_at_step = simulation.currentStep
            self._open()
            self._log(
                f"[OPESConvergence] Manually marked converged at step "
                f"{simulation.currentStep}; running {self._post_steps:,} more steps.")

    def run(self, simulation, max_steps):
        """Attach, run in check_interval batches, then detach.

        If the reporter is already attached to ``simulation.reporters``, it is
        not attached again: OpenMM already invokes ``report()`` at each stride
        via ``describeNextReport``, which would otherwise interleave with the
        batched ``simulation.step`` loop. Together with the per-step guard in
        ``report()`` (``_last_reported_step``), this stops the state machine
        from advancing twice on the same step if ``check_interval`` and batch
        boundaries misalign.
        """
        was_attached = self in simulation.reporters
        if not was_attached:
            simulation.reporters.append(self)
        steps_done = 0
        try:
            while not self._done and steps_done < max_steps:
                batch = min(self._interval, max_steps - steps_done)
                simulation.step(batch)
                steps_done += batch
        finally:
            if not was_attached:
                simulation.reporters.remove(self)

    # ------------------------------------------------------------------
    # OpenMM reporter protocol
    # ------------------------------------------------------------------

    def describeNextReport(self, simulation):
        steps = self._interval - simulation.currentStep % self._interval
        return (steps, False, False, False, False)

    def report(self, simulation, state):
        step = simulation.currentStep
        # Guard against double-reporting the same step. This can happen when
        # the reporter is already attached AND run() re-drives the loop, or when
        # check_interval and the step batches misalign so two reports land on
        # the same step. Advancing the convergence state machine twice for one
        # step would corrupt _consecutive_passes / _history.
        if self._last_reported_step == step:
            return
        self._last_reported_step = step

        self._open()
        zed, rct, nker, neff = self._force.getOPESMetrics(simulation.context, self._bias_idx)
        deposits = self._force.getNumOPESDeposits(simulation.context, self._bias_idx)
        new_deposit = not self._history or deposits > self._history[-1][0]
        if new_deposit:
            self._history.append((deposits, neff))

        # Don't evaluate convergence until warm-up gates pass.
        warming_up = (deposits < self._min_deposits or nker < self._min_kernels
                      or step < self._min_steps)

        drift = None
        if not warming_up and new_deposit and self._prev_rct is not None:
            drift = self._compute_drift(rct, self._prev_rct)
            if drift < self._tol:
                if self._consecutive_passes == 0:
                    self._first_pass_deposits = deposits
                self._consecutive_passes += 1
                if not self._converged and self._streak_is_long_enough(deposits):
                    self._converged = True
                    self._converged_at_step = step
                    self._log(
                        f"[OPESConvergence] Converged at step {step} "
                        f"({self._criterion}): drift={drift:.5f} < tol={self._tol:.5f} "
                        f"for {self._consecutive_passes} consecutive checks. "
                        f"Running {self._post_steps:,} more steps.")
            else:
                self._consecutive_passes = 0

        if self._verbose:
            self._log_check(step, rct, nker, neff, self._compute_signal(rct), drift, warming_up)

        if self._converged and step >= self._converged_at_step + self._post_steps:
            self._done = True
            self._log(
                f"[OPESConvergence] Post-convergence run complete at step {step}. "
                f"Total post-convergence steps: "
                f"{step - self._converged_at_step:,}.")

        if new_deposit:
            self._prev_rct = rct

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _streak_is_long_enough(self, deposits):
        if self._consecutive_passes < self._min_passes:
            return False
        if self._criterion != 'neff_rate':
            return True
        seen = deposits - self._history[0][0]
        return deposits - self._first_pass_deposits >= self._NEFF_SPAN * seen

    def _compute_signal(self, rct):
        """The monitored quantity, for display (the tests use :meth:`_compute_drift`)."""
        if self._criterion == 'rct_relative':
            return rct / max(abs(rct), self._kT)            # saturates at ±1 for |rct| > kT
        if self._criterion == 'neff_rate':
            (first, neff_first), (last, neff_last) = self._history[0], self._history[-1]
            return (neff_last - neff_first) / max(last - first, 1)   # per deposit
        return rct

    def _compute_drift(self, rct, prev_rct):
        """Criterion-aware drift used to evaluate convergence.

        For 'rct_relative' the displayed signal is useless, because it saturates once
        |rct| > kT. The unsaturated form |Δrct| / max(|rct|, |prev_rct|, kT) is
        |Δrct|/kT for small rct and the fractional change for large rct.
        """
        if self._criterion == 'neff_rate':
            return self._neff_imbalance()
        change = abs(rct - prev_rct)
        if self._criterion == 'rct_relative':
            change /= max(abs(rct), abs(prev_rct), self._kT)
        return change

    def _neff_imbalance(self):
        """|late − early| / (late + early) for the effective samples gained in the two
        halves of the recorded deposits; 1 if either half gained none."""
        (first, neff_first), (last, neff_last) = self._history[0], self._history[-1]
        middle = 0.5 * (first + last)
        i = bisect.bisect_left(self._history, (middle,))
        (n0, y0), (n1, y1) = self._history[i - 1], self._history[i]
        neff_middle = y0 + (y1 - y0) * (middle - n0) / (n1 - n0)
        early, late = neff_middle - neff_first, neff_last - neff_middle
        if early <= 0 or late <= 0:
            return 1.0
        return abs(late - early) / (late + early)

    def _log_check(self, step, rct, nker, neff, signal, drift, warming_up):
        if self._converged:
            tag = "  [converged]"
        elif warming_up:
            tag = "  [warmup]"
        else:
            tag = ""
        drift_str = f"{drift:8.5f}" if drift is not None else "     ---"
        passes_str = (f"  passes={self._consecutive_passes}/{self._min_passes}"
                      if drift is not None and not warming_up else "")
        self._log(
            f"step {step:>10d}  rct={rct:9.4f}  nker={int(nker):5d}  "
            f"neff={neff:8.1f}  signal={signal:9.4f}  drift={drift_str}"
            f"{passes_str}{tag}")

    def _open(self):
        if self._out is not None:
            return
        if self._file is None:
            self._out = sys.stdout
        elif isinstance(self._file, str):
            self._out = open(self._file, 'w')
        else:
            self._out = self._file

    def _log(self, msg):
        print(msg, file=self._out, flush=True)

    def __del__(self):
        if (self._out is not None
                and self._out is not sys.stdout
                and isinstance(self._file, str)):
            try:
                self._out.close()
            except Exception:
                pass
