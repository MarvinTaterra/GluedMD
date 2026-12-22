"""Stage 2 (OPES multithermal): bias evaluation + ECV mapping acceptance tests.

The multithermal bias expands a single CV_ENERGY over an inverse-temperature ladder
{β_l} (expanded-ensemble form):

    diff_l = -(β_l - β0)·U + ΔF_l/kT0
    V      = -kT0·(diffMax + log( Σ_l exp(diff_l - diffMax) / N ))
    dV/dU  =  kT0·Σ_l p_l·(β_l - β0),    p_l = softmax(diff)_l

The ΔF_l are initialised from the first observed energy U_0 (as PLUMED's
OPES_EXPANDED does): ΔF_l = kT0·(β_l - β0)·U_0, so diff_l = -(β_l - β0)·(U - U_0).
Starting from ΔF_l = 0 instead would make diff_l of order |U|/kT, one ladder
state would carry all the weight and the bias would be a constant. Before that
first update (which happens in the first integrator step) the bias is zero.

The GLUED force on each atom is -dV/dCV · dCV/dx = -dV/dU·(-F) = (dV/dU)·F, so the
total force (real + GLUED) is (1 + dV/dU)·F_ref.

Validates:
  1. value:    energy CV U == PE of the system without GLUED.
  2. no bias and no added force before the first update.
  3. bias:     after initialisation at U_0, V at another configuration matches the
               hand-computed reference.
  4. dV/dU:    (F_glued - F_ref) == dV/dU · F_ref (force-factor correctness).
  5. large |U|: the bias stays ladder-wide (not a constant) with U ~ -1e5 kJ/mol.
  6. N=1@T0:   a single reference-temperature state gives zero bias and zero added force.
  7. ΔF learning changes the bias at a fixed configuration.
  8. ΔF serialization round trip.
"""
import math
import openmm as mm
from openmm import unit
import gluedplugin as gp

N = 6
KB = 0.0083144621            # kJ/mol/K
KJ = unit.kilojoule_per_mole
KJNM = unit.kilojoule_per_mole / unit.nanometer
POS = [mm.Vec3(0.15 * i, 0.03 * ((-1) ** i), 0.01 * i) for i in range(N)]
DU_TARGET = 3.0             # kJ/mol: energy of the second test configuration above POS


def _add_forces(system, offset=0.0):
    if offset:
        # Constant energy shift (no force): mimics the large negative potential
        # energy of a condensed-phase system.
        shift = mm.CustomExternalForce("c0")
        shift.addGlobalParameter("c0", offset)
        shift.addParticle(0, [])
        system.addForce(shift)
    bond = mm.HarmonicBondForce()
    for i in range(N - 1):
        bond.addBond(i, i + 1, 0.15, 5000.0)
    system.addForce(bond)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for i in range(N):
        nb.addParticle(0.2 if i % 2 == 0 else -0.2, 0.30, 0.6)
    system.addForce(nb)


def _make_system(offset=0.0):
    s = mm.System()
    for _ in range(N):
        s.addParticle(12.0)
    _add_forces(s, offset)
    return s


def _ref_bias(U, betas, kT0, U0=0.0):
    """Hand-computed V and dV/dU for ΔF_l = kT0·(β_l - β0)·U0."""
    beta0 = 1.0 / kT0
    diff = [-(b - beta0) * (U - U0) for b in betas]
    dmax = max(diff)
    exps = [math.exp(d - dmax) for d in diff]
    s = sum(exps)
    V = -kT0 * (dmax + math.log(s / len(betas)))
    p = [e / s for e in exps]
    dVdU = kT0 * sum(p[l] * (betas[l] - beta0) for l in range(len(betas)))
    return V, dVdU


def _reference(platform, pos=POS, offset=0.0):
    sref = _make_system(offset)
    cref = mm.Context(sref, mm.VerletIntegrator(0.001), platform)
    cref.setPositions(pos)
    st = cref.getState(getEnergy=True, getForces=True)
    return st.getPotentialEnergy().value_in_unit(KJ), st.getForces()


def _glued(platform, betas, kT0, pace=500, pos=POS, init_at=None, offset=0.0):
    """Evaluate U, PE and forces at ``pos``.

    With ``init_at`` the ΔF_l are first initialised at that configuration: the
    first integrator step runs the bias update at step 0, which only records the
    observed energy (pace is large, so nothing else is learned).
    """
    s = _make_system(offset)
    f = gp.GluedForce()
    eidx = f.addCollectiveVariable(gp.GluedForce.CV_ENERGY, mm.vectori(), mm.vectord())
    params = mm.vectord([kT0] + list(betas))
    f.addBias(gp.GluedForce.BIAS_OPES_MULTITHERMAL, mm.vectori([eidx]),
              params, mm.vectori([pace]))
    s.addForce(f)
    integ = mm.VerletIntegrator(1e-6)
    c = mm.Context(s, integ, platform)
    if init_at is not None:
        c.setPositions(init_at)
        integ.step(1)
    c.setPositions(pos)
    st = c.getState(getEnergy=True, getForces=True)
    U = list(f.getLastCVValues(c))[eidx]
    PE = st.getPotentialEnergy().value_in_unit(KJ)
    F = st.getForces()
    return U, PE, F


def _max_force_diff(F_a, F_b, scale=0.0):
    """max over components of |F_a - (1 + scale)·F_b|."""
    return max(abs(F_a[a][c].value_in_unit(KJNM) - (1.0 + scale) * F_b[a][c].value_in_unit(KJNM))
               for a in range(N) for c in range(3))


def test_multithermal_bias(platform):
    PE_ref, F_ref = _reference(platform)
    # Second configuration: a small step against the force, DU_TARGET (about one kT)
    # higher in energy, so every ladder state keeps a visible weight.
    fr = [[F_ref[a][c].value_in_unit(KJNM) for c in range(3)] for a in range(N)]
    f2 = sum(x * x for row in fr for x in row)
    POS2 = [mm.Vec3(*(POS[a][c] - DU_TARGET * fr[a][c] / f2 for c in range(3))) for a in range(N)]
    PE_ref2, F_ref2 = _reference(platform, POS2)
    T0 = 300.0
    kT0 = KB * T0
    fmax = max(abs(F_ref2[a][c].value_in_unit(KJNM)) for a in range(N) for c in range(3))

    # --- multithermal over a temperature ladder ---
    temps = [300.0, 400.0, 500.0, 600.0]
    betas = [1.0 / (KB * T) for T in temps]

    # 1. value
    U, PE_g, F_g = _glued(platform, betas, kT0)
    assert abs(U - PE_ref) < max(1e-2, 1e-4 * abs(PE_ref)), f"U={U}, PE_ref={PE_ref}"
    print(f"  test_value: OK  (U={U:.4f}, PE_ref={PE_ref:.4f})")

    # 2. nothing is applied before the first update
    assert abs(PE_g - PE_ref) < 1e-3, f"bias before initialisation: {PE_g - PE_ref}"
    df0 = _max_force_diff(F_g, F_ref)
    assert df0 < 1e-3 * fmax, f"added force before initialisation: {df0}"
    print(f"  test_no_bias_before_first_update: OK  (V={PE_g-PE_ref:.2e}, max added F {df0:.2e})")

    # 3. bias V at POS2 after initialising ΔF at POS
    U2, PE_g2, F_g2 = _glued(platform, betas, kT0, pos=POS2, init_at=POS)
    V_ref, dVdU_ref = _ref_bias(U2, betas, kT0, U0=PE_ref)
    assert abs(U2 - PE_ref2) < max(1e-2, 1e-4 * abs(PE_ref2)), f"U2={U2}, PE_ref2={PE_ref2}"
    assert abs(U2 - PE_ref) > 0.5 * kT0, \
        f"test configurations too close in energy ({U2 - PE_ref:.3f} kJ/mol)"
    assert abs(V_ref) > 0.05 and abs(dVdU_ref) > 0.02, \
        f"reference bias is trivial (V={V_ref}, dV/dU={dVdU_ref})"
    V_g = PE_g2 - PE_ref2
    assert abs(V_g - V_ref) < 5e-3, f"V_glued={V_g:.5f}, V_ref={V_ref:.5f}"
    print(f"  test_bias_value: OK  (U-U0={U2-PE_ref:.3f}, V={V_g:.5f}, ref={V_ref:.5f}, "
          f"dV/dU_ref={dVdU_ref:.5f})")

    # 4. force factor: (F_glued - F_ref) == dV/dU * F_ref
    max_err = _max_force_diff(F_g2, F_ref2, scale=dVdU_ref)
    added = _max_force_diff(F_g2, F_ref2)
    assert max_err < 2e-3 * added, f"force-factor mismatch (max {max_err:.3e} of {added:.3f})"
    print(f"  test_force_factor: OK  (max |ΔF - dV/dU·F| {max_err:.2e}, added force up to {added:.2f} kJ/mol/nm)")

    # 5. same bias with a condensed-phase-sized energy: U ~ -1e5 kJ/mol must not
    #    collapse the ladder onto a single state (it did with ΔF_l starting at 0).
    OFF = -1.0e5
    PE_off, _ = _reference(platform, POS, OFF)
    PE_off2, F_off2 = _reference(platform, POS2, OFF)
    U3, PE_g3, F_g3 = _glued(platform, betas, kT0, pos=POS2, init_at=POS, offset=OFF)
    V_ref3, dVdU_ref3 = _ref_bias(U3, betas, kT0, U0=PE_off)
    V_g3 = PE_g3 - PE_off2
    assert abs(V_g3 - V_ref3) < 2e-2, f"offset: V_glued={V_g3:.4f}, V_ref={V_ref3:.4f}"
    assert abs(V_g3 - V_g) < 2e-2, f"bias depends on the energy zero: {V_g3:.4f} vs {V_g:.4f}"
    err3 = _max_force_diff(F_g3, F_off2, scale=dVdU_ref3)
    assert err3 < 2e-3 * fmax, f"offset: force-factor mismatch {err3:.3e}"
    print(f"  test_large_energy_offset: OK  (U={U3:.1f}, V={V_g3:.4f} vs {V_g:.4f} without offset)")

    # 6. N=1 at the reference temperature -> zero bias, zero added force
    beta0 = 1.0 / kT0
    U1, PE_1, F_1 = _glued(platform, [beta0], kT0, pos=POS2, init_at=POS)
    assert abs(PE_1 - PE_ref2) < max(1e-3, 1e-5 * abs(PE_ref2)), f"N=1 V={PE_1-PE_ref2}"
    max_df = _max_force_diff(F_1, F_ref2)
    assert max_df < 1e-3 * fmax, f"N=1 added force {max_df}"
    print(f"  test_single_state_at_T0_no_bias: OK  (V={PE_1-PE_ref2:.2e}, max added F {max_df:.2e})")

    # 7. ΔF learning runs: V at a FIXED config must change after stepping (ΔF updated),
    #    isolating the learning from the position-dependence of U. Stays finite throughout.
    #    Right after initialisation at POS the bias there is exactly zero.
    s = _make_system()
    f = gp.GluedForce()
    eidx = f.addCollectiveVariable(gp.GluedForce.CV_ENERGY, mm.vectori(), mm.vectord())
    f.addBias(gp.GluedForce.BIAS_OPES_MULTITHERMAL, mm.vectori([eidx]),
              mm.vectord([kT0] + list(betas)), mm.vectori([5]))   # pace=5
    s.addForce(f)
    integ = mm.LangevinMiddleIntegrator(T0 * unit.kelvin, 1.0 / unit.picosecond,
                                        0.0005 * unit.picosecond)
    c = mm.Context(s, integ, platform)
    c.setPositions(POS)
    integ.step(1)        # step 0: initialise ΔF from U(POS)
    c.setPositions(POS)
    V_before = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ) - PE_ref
    assert abs(V_before) < 1e-3, f"bias at the initialisation point should be 0, got {V_before}"
    finite = True
    for _ in range(30):
        integ.step(2)
        e = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
        if not math.isfinite(e):
            finite = False; break
    c.setPositions(POS)   # back to the reference config; ΔF has now been learned
    V_after = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ) - PE_ref
    assert finite, "energy went non-finite during multithermal dynamics"
    assert math.isfinite(V_after) and abs(V_after - V_before) > 1e-6, \
        f"ΔF learning did not change the bias at a fixed config (V_before={V_before:.4f}, V_after={V_after:.4f})"
    print(f"  test_deltaF_learning_runs: OK  (V@POS {V_before:.3f} -> {V_after:.3f} after learning)")

    # 8. ΔF serialization round-trip: the learned per-state ΔF (GPU-resident) and the
    #    update counter must survive getBiasState()/setBiasState(). Learn ΔF in run A,
    #    snapshot the bias state, then restore it into a fresh run B and confirm the bias
    #    at the SAME config matches A (and differs from the fresh, still unbiased, value).
    #    A restored state must also survive the step-0 update of the new context.
    def _mt_force():
        s = _make_system()
        f = gp.GluedForce()
        e = f.addCollectiveVariable(gp.GluedForce.CV_ENERGY, mm.vectori(), mm.vectord())
        f.addBias(gp.GluedForce.BIAS_OPES_MULTITHERMAL, mm.vectori([e]),
                  mm.vectord([kT0] + list(betas)), mm.vectori([5]))
        s.addForce(f)
        integ = mm.LangevinMiddleIntegrator(T0 * unit.kelvin, 1.0 / unit.picosecond,
                                            0.0005 * unit.picosecond)
        c = mm.Context(s, integ, platform)
        c.setPositions(POS)
        return f, c, integ

    fA, cA, iA = _mt_force()
    for _ in range(40):
        iA.step(2)
    cA.setPositions(POS)
    V_learned = cA.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ) - PE_ref
    blob = fA.getBiasState()

    fB, cB, iB = _mt_force()
    V_fresh = cB.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ) - PE_ref
    fB.setBiasState(blob)
    V_restored = cB.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ) - PE_ref
    assert abs(V_fresh - V_learned) > 1e-6, \
        f"ΔF did not move during learning (fresh={V_fresh:.4f}, learned={V_learned:.4f})"
    assert abs(V_restored - V_learned) < 1e-4, \
        f"ΔF serialization round-trip mismatch (learned={V_learned:.4f}, restored={V_restored:.4f})"
    iB.step(1)           # step 0 of the new context must not re-initialise ΔF
    cB.setPositions(POS)
    V_kept = cB.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ) - PE_ref
    assert abs(V_kept - V_learned) < 1e-4, \
        f"restored ΔF was overwritten at step 0 (learned={V_learned:.4f}, now={V_kept:.4f})"
    print(f"  test_deltaF_serialization: OK  (fresh {V_fresh:.3f}, learned {V_learned:.3f}, "
          f"restored {V_restored:.3f}, after step 0 {V_kept:.3f})")

    print("All multithermal bias tests passed.")
