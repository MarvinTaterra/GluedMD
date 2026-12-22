"""glued: Python API for the GLUED enhanced-sampling plugin.

Wraps ``gluedplugin.GluedForce`` so plain Python lists work everywhere and
common CVs and biases have named keyword-argument methods.

Minimal OPES example::

    import glued
    f = glued.Force(pbc=True, temperature=300.0)
    phi = f.add_dihedral([4, 6,  8, 14])
    psi = f.add_dihedral([6, 8, 14, 16])
    f.add_opes([phi, psi], sigma=0.05, gamma=10.0, pace=500)
    system.addForce(f)

All low-level ``GluedForce`` methods (``addCollectiveVariable``, ``addBias``)
and enum constants remain available on ``Force`` instances.

Plain numbers use OpenMM units (nm, ps, rad, kJ/mol, K, e); every numeric
argument also accepts an ``openmm.unit.Quantity`` and converts it.

Minimal OPES multithermal example (run cold, sample hot, reweight back)::

    import glued
    f = glued.Force(temperature=300.0)          # simulation temperature = temp0
    energy_cv, _ = f.add_multithermal(300.0, 600.0, n_temps=16, pace=500)
    system.addForce(f)                          # integrator must run at 300 K
    # … run dynamics, collecting per-frame U and V …
    U, V = [], []
    for _ in range(n_frames):
        integrator.step(stride)
        u, v = f.multithermal_uv(context)
        U.append(u); V.append(v)
    mean_at_500, ess = glued.reweight_to_temperature(U, V, 300.0, 500.0, observable)
"""

# Import openmm BEFORE gluedplugin: gluedplugin reuses openmm's SWIG std::vector
# typemaps (vectori/vectord) via %import, and that cross-module type table is only
# registered if openmm is loaded first. Importing gluedplugin first leaves the
# wrapper's vector arguments unrecognised (TypeError on every addCollectiveVariable).
import operator as _operator

import openmm as _mm
import openmm.unit as _unit
import gluedplugin as _gp

_R_KJ = 8.314462618e-3   # kJ / (mol · K)
_BAR = 0.0602214076      # 1 bar in kJ/mol/nm³

# Re-export the underlying class so callers can do ``isinstance(f, glued.GluedForce)``.
GluedForce = _gp.GluedForce


def _md(value):
    """``value`` in OpenMM's unit system if it is a Quantity, unchanged otherwise."""
    if _unit.is_quantity(value):
        return value.value_in_unit_system(_unit.md_unit_system)
    return value


def _int(value, name="index"):
    """An integer from an int, a numpy integer or a float without fraction (``5e2``)."""
    try:
        return _operator.index(value)
    except TypeError:
        if isinstance(value, float) and value.is_integer():
            return int(value)
        raise ValueError(f"{name} must be an integer, got {value!r}") from None


def _is_sequence(value):
    return hasattr(value, '__iter__') and not isinstance(value, str)


def _vi(seq):
    v = _mm.vectori()
    for x in seq:
        v.append(_int(x))
    return v


def _vd(seq):
    v = _mm.vectord()
    for x in _md(seq):
        v.append(float(_md(x)))
    return v


def _scalar_or_list(val, n):
    """Return a list of length n in md units, broadcasting a scalar."""
    val = _md(val)
    if _is_sequence(val):
        out = [_md(x) for x in val]
        if len(out) != n:
            raise ValueError(f"expected {n} values, got {len(out)}")
        return out
    return [val] * n


def _flat(values):
    """Flatten positions given as (x, y, z) rows or as one flat list, in md units."""
    out = []
    for row in _md(values):
        row = _md(row)
        out.extend((_md(x) for x in row) if _is_sequence(row) else [row])
    return out


def _series(values):
    """Values per frame as a float array in md units; a list may hold Quantities."""
    import numpy as np
    values = _md(values)
    if isinstance(values, (list, tuple)):
        values = [_md(x) for x in values]
    return np.asarray(values, dtype=float)


class Force(_gp.GluedForce):
    """``GluedForce`` with a Python interface.

    Parameters
    ----------
    pbc : bool
        Enable periodic boundary conditions (default False).
    temperature : float or None
        System temperature in K. Required for temperature-dependent biases
        (OPES, multithermal, MetaD, EDS) unless passed to the bias method.
    group : int or None
        OpenMM force group (0 to 31). Leave None for the default group.
    """

    def __init__(self, *, pbc=False, temperature=None, group=None):
        super().__init__()
        self._temperature = None if temperature is None else float(_md(temperature))
        if pbc:
            self.setUsesPeriodicBoundaryConditions(True)
        if temperature is not None:
            self.setTemperature(self._temperature)
        if group is not None:
            self.setForceGroup(_int(group, "group"))

    # ------------------------------------------------------------------
    # Override raw methods to accept plain Python lists
    # ------------------------------------------------------------------

    def addCollectiveVariable(self, cv_type, atoms, params=()):
        return super().addCollectiveVariable(
            int(cv_type),
            atoms if isinstance(atoms, _mm.vectori) else _vi(atoms),
            params if isinstance(params, _mm.vectord) else _vd(params),
        )

    def addBias(self, bias_type, cv_indices, params=(), int_params=()):
        return super().addBias(
            int(bias_type),
            cv_indices if isinstance(cv_indices, _mm.vectori) else _vi(cv_indices),
            params if isinstance(params, _mm.vectord) else _vd(params),
            int_params if isinstance(int_params, _mm.vectori) else _vi(int_params),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_kT(self, temperature):
        T = temperature if temperature is not None else self._temperature
        if T is None:
            raise ValueError(
                "temperature is required; pass temperature=... to Force() "
                "or to the bias method"
            )
        return _R_KJ * float(_md(T))

    def _cv_list(self, cvs):
        return list(cvs) if _is_sequence(cvs) else [cvs]

    # ==================================================================
    # CV convenience methods
    # ==================================================================

    def add_distance(self, atoms):
        """Distance between two atoms (nm)."""
        return self.addCollectiveVariable(_gp.GluedForce.CV_DISTANCE, atoms)

    def add_angle(self, atoms):
        """Angle at the middle atom of a triplet (radians)."""
        return self.addCollectiveVariable(_gp.GluedForce.CV_ANGLE, atoms)

    def add_dihedral(self, atoms):
        """Torsion angle of four atoms (radians, −π … π)."""
        return self.addCollectiveVariable(_gp.GluedForce.CV_DIHEDRAL, atoms)

    def add_com_distance(self, group_a, group_b):
        """Distance between the centres of mass of two atom groups (nm).

        GLUED computes each centre of mass from unwrapped coordinates, so a
        group may contain several molecules without jumping when OpenMM wraps
        them individually. Each group must be whole (not split across the
        periodic box) in the coordinates passed to ``setPositions``. With
        ``pbc=True``, GLUED applies the minimum-image convention to the vector
        between the centres.
        """
        atoms = list(group_a) + list(group_b)
        return self.addCollectiveVariable(
            _gp.GluedForce.CV_COM_DISTANCE, atoms, [len(group_a)]
        )

    def add_gyration(self, atoms):
        """Mass-weighted radius of gyration of an atom selection (nm).

        GLUED computes this from unwrapped coordinates with no minimum image,
        so the selection must be whole in the coordinates passed to
        ``setPositions``. It may span several molecules and more than half a
        box length.
        """
        return self.addCollectiveVariable(_gp.GluedForce.CV_GYRATION, atoms)

    def add_coordination(self, group_a, group_b, r0, n=6, m=12):
        """Coordination number using a rational switching function
        f(r) = (1 − (r/r0)ⁿ) / (1 − (r/r0)ᵐ).

        Parameters
        ----------
        group_a, group_b : list[int]
            Atom indices for the two groups.
        r0 : float
            Switching distance (nm).
        n, m : float
            Numerator and denominator exponents of the switch (default 6, 12).

        Notes
        -----
        The low-level layout is ``atoms = [len(group_a), *group_a, *group_b]``
        and ``params = [r0, n, m]`` (the group-A size sits in the first atom
        slot, not in ``params``). PLUMED's ``D_0`` offset is not implemented and
        is not exposed here. An atom listed in both groups is not paired with
        itself.
        """
        atoms = [len(group_a)] + list(group_a) + list(group_b)
        return self.addCollectiveVariable(
            _gp.GluedForce.CV_COORDINATION, atoms, [r0, n, m]
        )

    def add_rmsd(self, atoms, reference_positions):
        """RMSD to a reference structure without fitting (nm).

        Evaluates ``sqrt(mean_i |r_i − r_i^ref|²)`` in the lab frame without
        translating or rotating the structure onto the reference, so the value
        grows when the molecule diffuses or tumbles. Use this for restrained or
        fixed-position groups; for a shape comparison invariant under rigid-body
        motion, use :meth:`add_drmsd`.

        Uses the unwrapped coordinates returned by ``Context.getState()``, so
        the value does not jump when OpenMM wraps the molecule into the box.

        Parameters
        ----------
        atoms : list[int]
        reference_positions : sequence of (x, y, z) in nm.
        """
        params = _flat(reference_positions)
        return self.addCollectiveVariable(_gp.GluedForce.CV_RMSD, atoms, params)

    def add_drmsd(self, atom_pairs, ref_distances):
        """Distance-RMSD.

        Parameters
        ----------
        atom_pairs : flat list [a0, b0, a1, b1, …].
        ref_distances : reference pairwise distances (nm), same order as pairs.
        """
        return self.addCollectiveVariable(
            _gp.GluedForce.CV_DRMSD, atom_pairs, ref_distances
        )

    def add_contact_map(self, pairs, *, r0, n=6, m=12, w=1.0):
        """Contact map (weighted sum of rational switching functions over atom pairs).

        Parameters
        ----------
        pairs : flat list [a0, b0, a1, b1, …].
        r0, n, m, w : per-pair scalars or lists.

        Notes
        -----
        The low-level layout uses 4 parameters per pair: ``[r0, n, m, w]``.
        PLUMED's per-pair reference offset is not implemented and is not exposed.
        """
        n_pairs = len(pairs) // 2
        r0_  = _scalar_or_list(r0,  n_pairs)
        n_   = _scalar_or_list(n,   n_pairs)
        m_   = _scalar_or_list(m,   n_pairs)
        w_   = _scalar_or_list(w,   n_pairs)
        params = []
        for i in range(n_pairs):
            params.extend([r0_[i], n_[i], m_[i], w_[i]])
        return self.addCollectiveVariable(_gp.GluedForce.CV_CONTACTMAP, pairs, params)

    def add_path(self, atoms, frames, lambda_):
        """Path CV returning (s, z) (Branduardi, Gervasio & Parrinello 2007).

        Returns the index of s; z is at index + 1. With N frames, s runs from 1
        (first frame) to N (last frame) and z is the squared distance from the
        path in nm². Frame distance is the mean squared displacement
        ``mean_i |r_i − r_i^frame|²`` without fitting, so the molecule must not
        translate or rotate relative to the frames.

        Parameters
        ----------
        atoms : list[int]
            Atoms defining the path space.
        frames : list
            Reference frames, each (N, 3) or a flat list of 3*N values, in nm.
        lambda_ : float
            Smoothing parameter in nm⁻². A common choice is 2.3 divided by the
            mean squared displacement between neighbouring frames.
        """
        params = [lambda_, len(frames)]
        for frame in frames:
            params.extend(_flat(frame))
        return self.addCollectiveVariable(_gp.GluedForce.CV_PATH, atoms, params)

    def add_position(self, atom, component):
        """Cartesian position of a single atom.

        component : 0=x, 1=y, 2=z (nm).

        This is the unwrapped coordinate returned by ``Context.getState()``
        (continuous in time), not the coordinate folded into the periodic box.
        """
        return self.addCollectiveVariable(
            _gp.GluedForce.CV_POSITION, [atom], [component]
        )

    def add_plane(self, plane_atoms, component=2):
        """One Cartesian component of the unit normal to the plane through three atoms.

        Parameters
        ----------
        plane_atoms : sequence of 3 atom indices defining the plane.
        component : int
            ``0=nx, 1=ny, 2=nz`` of the unit normal n̂ = (B−A)×(C−A)/|…|.

        Notes
        -----
        A signed point-to-plane distance is not implemented (see
        :meth:`add_plane_distance`).
        """
        plane_atoms = list(plane_atoms)
        if len(plane_atoms) != 3:
            raise ValueError("plane_atoms must be exactly 3 atom indices")
        if int(component) not in (0, 1, 2):
            raise ValueError("component must be 0=nx, 1=ny, or 2=nz")
        return self.addCollectiveVariable(
            _gp.GluedForce.CV_PLANE, plane_atoms, [int(component)]
        )

    def add_plane_distance(self, plane_atoms, query_atom):
        """Not implemented: CV_PLANE returns a unit-normal component, not a
        point-to-plane distance. Use :meth:`add_plane` for the normal component."""
        raise NotImplementedError(
            "signed point-to-plane distance is not implemented; CV_PLANE "
            "returns a component of the plane's unit normal. Use "
            "add_plane(plane_atoms, component) instead."
        )

    def add_projection(self, atom_a, atom_b, direction):
        """Projection of the vector (a→b) onto a fixed direction (nm).

        Parameters
        ----------
        atom_a, atom_b : int
            Atom indices; the vector is r_b − r_a.
        direction : sequence of 3 floats
            Projection axis (normalised internally).

        Notes
        -----
        Uses a fixed direction (``params=[nx,ny,nz]``), not a dynamic two-atom
        axis.
        """
        direction = list(direction)
        if len(direction) != 3:
            raise ValueError("direction must be a 3-vector (nx, ny, nz)")
        return self.addCollectiveVariable(
            _gp.GluedForce.CV_PROJECTION, [atom_a, atom_b], direction
        )

    def add_dipole(self, atoms, charges, component=3):
        """Electric dipole moment of an atom group (e·nm).

        Parameters
        ----------
        atoms : list[int]
            Atom indices in the group.
        charges : sequence of float
            Per-atom charges (e), one per atom. GLUED does not read charges
            from the System's NonbondedForce.
        component : int
            ``0=x, 1=y, 2=z, 3=|μ|`` (magnitude). Default 3.

        Notes
        -----
        Low-level layout: ``params = [q0, …, qN-1, component]``. For a
        non-neutral group, GLUED subtracts the mean charge from each atom
        (PLUMED's Q/N neutralisation).
        """
        atoms = list(atoms)
        charges = _scalar_or_list(charges, len(atoms))
        if int(component) not in (0, 1, 2, 3):
            raise ValueError("component must be 0=x, 1=y, 2=z, or 3=|mu|")
        return self.addCollectiveVariable(
            _gp.GluedForce.CV_DIPOLE, atoms, list(charges) + [int(component)]
        )

    def add_volume(self):
        """Simulation box volume (nm³). Read-only: a bias on it is rejected.

        The System must be periodic.
        """
        return self.addCollectiveVariable(_gp.GluedForce.CV_VOLUME, [], [])

    def add_cell(self, component):
        """Box edge length (nm).  component: 0=|a|, 1=|b|, 2=|c|.

        Cell angles are not available. Like :meth:`add_volume`, this CV is
        read-only: it has no atomic gradient, so creating a Context with a bias on
        it fails. The System must be periodic.
        """
        return self.addCollectiveVariable(_gp.GluedForce.CV_CELL, [], [component])

    def add_puckering(self, ring_atoms, component):
        """Ring-puckering coordinate of a five- or six-membered ring.

        ring_atoms : the ring atoms in bonded order (5 or 6 atoms).
        component  : six-membered ring (Cremer & Pople 1975):
                     0 = total amplitude Q (nm), 1 = θ, 2 = φ (rad);
                     five-membered ring (torsion-based, Huang et al. 2014):
                     0 = amplitude (rad), 1 = phase φ (rad).

        Gradients are exact for both ring sizes.
        """
        return self.addCollectiveVariable(
            _gp.GluedForce.CV_PUCKERING, ring_atoms, [len(ring_atoms), component]
        )

    def add_secondary_structure(self, atoms, subtype, r0=0.08, n=8, m=12):
        """Secondary-structure content: number of six-residue segments matching
        an α-helix or β-sheet, following PLUMED's ALPHARMSD, ANTIBETARMSD and
        PARABETARMSD with their default ``TYPE=DRMSD``.

        For each 30-atom window, GLUED computes the distance RMSD to an ideal
        template over all non-bonded atom pairs (template distance > 0.17 nm)
        and sums ``(1 − (d/r0)ⁿ) / (1 − (d/r0)ᵐ)`` over windows. Because only
        interatomic distances enter, the CV is invariant under rotation and
        translation, and with ``pbc=True`` distances use the minimum image.

        atoms   : flat list of backbone atoms, 5 per residue in order
                  (N, CA, CB, C, O). Alpha needs ≥ 6 consecutive residues
                  (30 atoms; one window per residue i..i+5). Beta needs a
                  multiple of 30 atoms: each block of 30 is one pair of
                  three-residue strands chosen by the caller. Glycine has no
                  CB; pass its HA2.
        subtype : 0=alpha-helix, 1=antiparallel-beta, 2=parallel-beta.
        r0      : switching distance in nm (PLUMED default 0.08).
        n, m    : switching exponents (PLUMED defaults 8 and 12).

        GLUED uses its own templates rather than PLUMED's tables: the α-helix
        uses Engh & Huber bond geometry with φ/ψ = −57°/−47°, and the sheets
        average strand pairs from high-resolution PDB structures
        (``tools/gen_secstr_templates.py``). They differ from PLUMED's by a
        distance RMSD of 0.01 nm (α), 0.02 nm (antiparallel) and 0.02 to
        0.03 nm (parallel), so near-ideal segments score the same in both while
        segments near the switching distance differ in the second decimal place.

        Parallel sheets have two registers; GLUED compares each block with both
        and uses the closer one.
        """
        return self.addCollectiveVariable(
            _gp.GluedForce.CV_SECONDARY_STRUCTURE, atoms, [subtype, r0, n, m]
        )

    def add_pca(self, atoms, mean_positions, eigenvector):
        """Projection of (positions − mean) onto a principal-component vector.

        atoms          : atom indices (length N).
        mean_positions : reference/mean structure, shape (N, 3) or flat length-3N,
                         in nm.
        eigenvector    : unit PC vector, same shape as mean_positions.

        Returns the CV index.  The CV value is in nm (same units as positions).
        """
        flat_mean = _flat(mean_positions)
        flat_ev   = _flat(eigenvector)
        if len(flat_mean) != 3 * len(atoms) or len(flat_ev) != 3 * len(atoms):
            raise ValueError("mean_positions and eigenvector must each have 3*len(atoms) values")
        return self.addCollectiveVariable(
            _gp.GluedForce.CV_PCA, atoms, flat_mean + flat_ev
        )

    def add_ermsd(self, atoms_per_residue, reference_positions, cutoff=2.4):
        """Bottaro eRMSD for RNA structural similarity.

        atoms_per_residue  : list of three base-atom indices per residue, in the
                             order that defines the local frame (as in PLUMED):
                             [C2, C4, C6] for pyrimidines (C, U, T) and
                             [C2, C6, C4] for purines (A, G). 2 to 64 residues.
                             E.g. [[0,1,2], [3,4,5], ...].
        reference_positions: atom positions for the reference structure,
                             indexable by the same atom indices, in nm.
                             Only the atoms in atoms_per_residue are used.
        cutoff             : dimensionless cutoff on the scaled vector r̃
                             (default 2.4, Bottaro 2014; r̃ = (x/0.5, y/0.5, z/0.3)
                             with x, y, z in nm). Not a distance in nm.

        Returns the CV index.  Pre-computes the 4D Bottaro G-vectors from the
        reference positions; the kernel uses these at every step. The gradient
        is exact (it includes the rotation of each residue's local frame).
        """
        import math as _math

        N = len(atoms_per_residue)
        flat_atoms = [a for triplet in atoms_per_residue for a in triplet]

        # Bottaro (2014) form factors and parameters
        ff0, ff1, ff2 = 2.0, 2.0, 1.0 / 0.3
        gamma = _math.pi / cutoff
        maxdist = cutoff / ff0

        def _frame(p0, p1, p2):
            cx = (p0[0]+p1[0]+p2[0]) / 3.0
            cy = (p0[1]+p1[1]+p2[1]) / 3.0
            cz = (p0[2]+p1[2]+p2[2]) / 3.0
            ax, ay, az = p0[0]-cx, p0[1]-cy, p0[2]-cz
            la = _math.sqrt(ax*ax + ay*ay + az*az) or 1e-8
            e1 = [ax/la, ay/la, az/la]
            bx, by, bz = p1[0]-cx, p1[1]-cy, p1[2]-cz
            dx = ay*bz - az*by; dy = az*bx - ax*bz; dz = ax*by - ay*bx
            ld = _math.sqrt(dx*dx + dy*dy + dz*dz) or 1e-8
            e3 = [dx/ld, dy/ld, dz/ld]
            e2 = [e3[1]*e1[2]-e3[2]*e1[1],
                  e3[2]*e1[0]-e3[0]*e1[2],
                  e3[0]*e1[1]-e3[1]*e1[0]]
            return [cx, cy, cz], e1, e2, e3

        def _gvec(ci, e1i, e2i, e3i, cj):
            drx, dry, drz = cj[0]-ci[0], cj[1]-ci[1], cj[2]-ci[2]
            dist = _math.sqrt(drx*drx + dry*dry + drz*drz)
            if dist >= maxdist:
                return [0.0, 0.0, 0.0, 0.0]
            rt0 = (drx*e1i[0]+dry*e1i[1]+drz*e1i[2]) * ff0
            rt1 = (drx*e2i[0]+dry*e2i[1]+drz*e2i[2]) * ff1
            rt2 = (drx*e3i[0]+dry*e3i[1]+drz*e3i[2]) * ff2
            rtn = _math.sqrt(rt0*rt0 + rt1*rt1 + rt2*rt2)
            if rtn <= 1e-8:
                return [rt0, rt1, rt2, 2.0/gamma]
            if rtn >= cutoff:
                return [0.0, 0.0, 0.0, 0.0]
            sc = _math.sin(gamma*rtn) / (rtn*gamma)
            co = _math.cos(gamma*rtn)
            return [sc*rt0, sc*rt1, sc*rt2, (1.0+co)/gamma]

        def _pos(idx):
            return _flat([reference_positions[idx]])

        frames = [_frame(_pos(t[0]), _pos(t[1]), _pos(t[2])) for t in atoms_per_residue]
        gvecs = []
        for i in range(N):
            ci, e1i, e2i, e3i = frames[i]
            for j in range(N):
                if j == i:
                    continue
                gvecs.extend(_gvec(ci, e1i, e2i, e3i, frames[j][0]))

        params = [float(N), float(cutoff)] + gvecs
        return self.addCollectiveVariable(_gp.GluedForce.CV_ERMSD, flat_atoms, params)

    def add_expression(self, expression, input_cvs):
        """Algebraic expression CV (Lepton parser).

        expression : string using cv0, cv1, … for *input_cvs*.
        input_cvs : list of CV indices to bind to cv0, cv1, …
        """
        return self.addExpressionCV(expression, _vi(input_cvs))

    # ==================================================================
    # Bias convenience methods
    # ==================================================================

    def add_harmonic(self, cvs, kappa, at, *, periodic=False):
        """Harmonic restraint: V = ½ κ (s − s₀)².

        Parameters
        ----------
        cvs : int or list[int]  CV index/indices.
        kappa : float or list  Force constant(s) (kJ/mol/unit²).
        at : float or list  Equilibrium value(s).
        periodic : bool  Wrap the difference to (−π, π]. Dihedrals and puckering
            phases are always wrapped; set this for an expression that is an angle.
        """
        cvs   = self._cv_list(cvs)
        kappa = _scalar_or_list(kappa, len(cvs))
        at    = _scalar_or_list(at,    len(cvs))
        params = []
        for k, s in zip(kappa, at):
            params.extend([k, s])
        return self.addBias(
            _gp.GluedForce.BIAS_HARMONIC, cvs, params, [1 if periodic else 0]
        )

    def add_upper_wall(self, cv, at, kappa, n=2, eps=0.0):
        """One-sided upper wall: V = κ·δⁿ·exp(eps·δ) with δ = s − at, for s > at.

        With the default ``eps=0`` this is the plain polynomial wall κ·(s − at)ⁿ.
        ``eps`` is an exponential stiffening rate (1/CV unit), not PLUMED's
        ``EPS`` length scale: to reproduce PLUMED's κ·((s − at)/EPS)ⁿ pass
        ``kappa=κ/EPS**n`` and leave ``eps=0``.

        On a dihedral or a puckering phase δ is wrapped to (−π, π], so the wall
        acts on the half circle above ``at`` and ends with a jump at ``at + π``.
        Confine an angle to a range with an upper and a lower wall whose jumps lie
        far from it.
        """
        return self.addBias(
            _gp.GluedForce.BIAS_UPPER_WALL, [cv], [at, kappa, eps, n]
        )

    def add_lower_wall(self, cv, at, kappa, n=2, eps=0.0):
        """One-sided lower wall: V = κ·δⁿ·exp(eps·δ) with δ = at − s, for s < at.

        See :meth:`add_upper_wall` for the meaning of ``eps`` (default 0: plain
        polynomial wall).
        """
        return self.addBias(
            _gp.GluedForce.BIAS_LOWER_WALL, [cv], [at, kappa, eps, n]
        )

    def add_linear(self, cvs, k):
        """Linear coupling: V = +k·s (force −k on the CV).

        Parameters
        ----------
        cvs : int or list[int]
        k : float or list  Coupling constant(s) (kJ/mol/unit).

        A term linear in an angle jumps at ±π. For a dihedral use a periodic
        function of it, e.g. ``add_expression("cos(cv0)", [phi])``.
        """
        cvs = self._cv_list(cvs)
        k   = _scalar_or_list(k, len(cvs))
        return self.addBias(_gp.GluedForce.BIAS_LINEAR, cvs, k)

    def add_abmd(self, cvs, kappa, to):
        """Adiabatic Bias MD (ABMD) restraint (Marchi & Ballone 1999).

        Applies a harmonic restoring force whenever a CV moves away from
        its closest approach to *to*.

        Parameters
        ----------
        cvs : int or list[int]
        kappa : float or list
            Spring constant(s) in kJ/mol per CV-unit⁴:
            V = κ/2·(ρ − ρ_min)² with ρ = (s − to)².
        to : float or list
            Target value(s).
        """
        cvs   = self._cv_list(cvs)
        kappa = _scalar_or_list(kappa, len(cvs))
        to    = _scalar_or_list(to,    len(cvs))
        params = []
        for k, t in zip(kappa, to):
            params.extend([k, t])
        return self.addBias(_gp.GluedForce.BIAS_ABMD, cvs, params)

    def add_opes(self, cvs, sigma=None, *, gamma=10.0, pace=500,
                 temperature=None, sigma_min=None, max_kernels=100000,
                 mode='metad', adaptive_sigma_stride=None):
        """OPES bias.

        Parameters
        ----------
        cvs : int or list[int]
            CV index or indices.
        sigma : float, list, ``None``, or ``'adaptive'``
            Initial OPES kernel bandwidth per CV (in CV units). Set to
            ``None`` (default) or ``'adaptive'`` for fully adaptive σ: GLUED
            tracks a per-step Welford running variance and adjusts kernel widths
            as the run explores new regions (PLUMED's ``SIGMA=ADAPTIVE``).
            A positive value is the starting width. In ``'metad'`` and
            ``'explore'`` Silverman's rule rescales it on every deposit
            (PLUMED's default); ``'fixed_uniform'`` keeps it.
        gamma : float
            Biasfactor γ > 1 (default 10).
        pace : int
            Deposition stride in steps (default 500).
        temperature : float or None
            Override Force-level temperature (K).
        sigma_min : float or None
            Minimum sigma. With explicit ``sigma``, defaults to 5 % of
            the smallest σ (PLUMED: no minimum) and must not exceed it. With
            adaptive σ, defaults to 1e-3 in CV units (PLUMED: 1e-6); pass a
            smaller value for a CV whose natural fluctuations are that small.
        max_kernels : int
            OPES kernel table capacity (default 100,000).
        mode : {'metad', 'explore', 'fixed_uniform'}, default 'metad'
            * ``'metad'``: standard OPES_METAD, well-tempered target with
              Silverman σ rescaling and bias prefactor (γ−1)/γ.
              Reference: Invernizzi & Parrinello, JPCL 11:2731 (2020).
            * ``'explore'``: OPES_METAD_EXPLORE, well-tempered sampled
              distribution estimated with a plain (unweighted) KDE on biased
              samples, with bias prefactor (γ−1). Use when CVs may be
              degenerate or the barrier height is unknown. GLUED broadens your
              σ internally by √γ; pass the same σ you would use with METAD.
              Reference: Invernizzi, Piaggi & Parrinello, JCTC 18:3988 (2022).
            * ``'fixed_uniform'``: uniform target (γ→∞ equivalent) with fixed σ.
              Specialised and rarely needed. Not compatible with adaptive σ.
        adaptive_sigma_stride : int or None
            Used only in fully adaptive mode. Number of steps before OPES kernel
            deposition starts (warm-up window over which the running variance
            stabilises). Defaults to ``10 * pace``, matching PLUMED.
        """
        variant_map = {'metad': 0, 'fixed_uniform': 1, 'explore': 2}
        if mode not in variant_map:
            raise ValueError(
                f"mode must be one of {list(variant_map)}, got {mode!r}")
        import math as _math
        if mode == 'explore':
            if not (gamma > 1.0 and _math.isfinite(gamma)):
                raise ValueError(
                    "OPES EXPLORE requires finite gamma > 1 (no BIASFACTOR=inf)")
        variant = variant_map[mode]

        # Detect fully-adaptive σ.  Sentinel passed to the kernel is sigma=0.0.
        adaptive = (sigma is None
                    or (isinstance(sigma, str) and sigma.lower() == 'adaptive'))
        if adaptive and mode == 'fixed_uniform':
            raise ValueError(
                "mode='fixed_uniform' is incompatible with adaptive σ; "
                "pass an explicit sigma value.")

        cvs = self._cv_list(cvs)
        kT  = self._resolve_kT(temperature)

        if adaptive:
            sigma_list = [0.0] * len(cvs)            # sentinel
            s_min      = (_md(sigma_min) if sigma_min is not None else 1e-3)
        else:
            sigma_list = _scalar_or_list(sigma, len(cvs))
            s_min      = (_md(sigma_min) if sigma_min is not None
                          else min(sigma_list) * 0.05)

        pace       = _int(pace, "pace")
        params     = [kT, float(gamma)] + sigma_list + [float(s_min)]
        int_params = [variant, pace, _int(max_kernels, "max_kernels")]
        if adaptive:
            int_params.append(_int(adaptive_sigma_stride, "adaptive_sigma_stride")
                              if adaptive_sigma_stride is not None else 10 * pace)
        elif adaptive_sigma_stride is not None:
            raise ValueError(
                "adaptive_sigma_stride is only used when sigma is None or "
                "'adaptive'; remove it or set sigma=None.")
        return self.addBias(_gp.GluedForce.BIAS_OPES, cvs, params, int_params)

    def add_metad(self, cvs, sigma, height, pace, *, grid_min, grid_max,
                  bins=100, periodic=False, gamma=None, temperature=None):
        """Well-tempered metadynamics on a fixed grid (1 to 3 CVs).

        Parameters
        ----------
        cvs : int or list[int]
        sigma : float or list  Hill width per CV.
        height : float  Initial Gaussian height (kJ/mol).
        pace : int  Hill deposition stride (steps).
        grid_min, grid_max : float or list  Grid boundaries per CV.
        bins : int or list  Number of grid bins per CV (default 100). The grid
            spacing must not exceed sigma.
        periodic : bool or list  Whether each CV is periodic (default False).
        gamma : float or None  Biasfactor; None → non-tempered (classic MetaD).
        temperature : float or None  Override Force-level temperature (K).
        """
        cvs   = self._cv_list(cvs)
        D     = len(cvs)
        kT    = self._resolve_kT(temperature)
        gamma = float(gamma) if gamma is not None else 0.0
        sigma    = _scalar_or_list(sigma,    D)
        g_min    = _scalar_or_list(grid_min, D)
        g_max    = _scalar_or_list(grid_max, D)
        bins_    = _scalar_or_list(bins,     D)
        periodic_ = _scalar_or_list(periodic, D)
        params     = [float(_md(height))] + sigma + [gamma, kT] + g_min + g_max
        int_params = [_int(pace, "pace")] + [_int(b, "bins") for b in bins_] + \
                     [1 if p else 0 for p in periodic_]
        return self.addBias(_gp.GluedForce.BIAS_METAD, cvs, params, int_params)

    def add_moving_restraint(self, cvs, schedule):
        """Time-varying harmonic restraint.

        Parameters
        ----------
        cvs : int or list[int]
        schedule : list of (step, kappa, at) tuples.
            kappa and at may be scalars (same for all CVs) or lists.
            Values are linearly interpolated between schedule points.
        """
        cvs = self._cv_list(cvs)
        D   = len(cvs)
        params = []
        for entry in schedule:
            step, kappa, at = entry
            kappa = _scalar_or_list(kappa, D)
            at    = _scalar_or_list(at,    D)
            params.append(float(step))
            for k, s in zip(kappa, at):
                params.extend([k, s])
        return self.addBias(
            _gp.GluedForce.BIAS_MOVING_RESTRAINT, cvs, params, [len(schedule)]
        )

    def add_eds(self, cvs, target, max_range=None, *, pace=500, temperature=None):
        """EDS adaptive linear restraint (White & Voth, JCTC 2014).

        Parameters
        ----------
        cvs : int or list[int]
        target : float or list  Target mean value(s) for each CV.
        max_range : float or list or None
            Cap on a single coupling update (kJ/mol per CV unit; default 25 kT).
            It limits each step of the adaptation, not the coupling itself.
        pace : int
            Averaging period in steps (default 500). The bias updates the
            coupling once per period from the CV mean and variance over that
            period, so ``pace`` must be at least 2.
        temperature : float or None  Override Force-level temperature.
        """
        pace = _int(pace, "pace")
        if pace < 2:
            raise ValueError("EDS pace must be at least 2 steps (the update needs "
                             "the CV variance over the averaging period)")
        cvs    = self._cv_list(cvs)
        D      = len(cvs)
        kT     = self._resolve_kT(temperature)
        target = _scalar_or_list(target, D)
        if max_range is None:
            max_range = [25.0 * kT] * D
        else:
            max_range = _scalar_or_list(max_range, D)
        params = []
        for t, r in zip(target, max_range):
            params.extend([float(t), float(r)])
        params.append(kT)
        return self.addBias(_gp.GluedForce.BIAS_EDS, cvs, params, [pace])

    # ==================================================================
    # OPES multithermal (energy as CV) — Stage 3/4
    # ==================================================================

    def add_energy_cv(self):
        """Add a total-potential-energy collective variable.

        Evaluates the system's unbiased potential energy U on the GPU in a
        linked inner context holding every System force except GluedForces,
        so the bias never enters U. Its per-atom Jacobian is dU/dx = −F. OPES
        multithermal expands this CV.

        Returns
        -------
        int
            The CV index.

        Notes
        -----
        * Requires the CUDA or OpenCL platform (the Reference platform has no
          device-resident inner context).
        * The inner context holds copies of the forces made at Context creation.
          Call ``force.refreshEnergyCV(context)`` after
          ``updateParametersInContext()`` on another force; global parameters
          set with ``context.setParameter()`` propagate automatically.
        * ``getState(getParameterDerivatives=True)`` reports derivatives of the
          unbiased energy and omits the bias on this CV.
        * The inner context omits constraints and virtual sites; both work
          without copying them. Constraints contribute no potential energy or
          force, so constrained systems (H-bond constraints, rigid water) work.
          Virtual-site water and force fields are supported (OPC, TIP4P-Ew,
          TIP4P-D, TIP5P, a99SB-disp): the outer context's virtual-site
          machinery redistributes the bias force on a virtual site to its parent
          atoms after the chain-rule scatter (validated in
          ``tests/test_cv_energy_vsite.py``). Assumes a standard integrator that
          recomputes virtual-site positions each step.
        """
        return self.addCollectiveVariable(_gp.GluedForce.CV_ENERGY, [], [])

    def add_multithermal(self, temp_min, temp_max, n_temps=16, *,
                         temp0=None, temps=None, pace=500, spacing='geometric',
                         observation_steps=100, pressure=None):
        """OPES multithermal: sample a temperature range from one replica.

        Adds a total-energy CV (:meth:`add_energy_cv`) and expands it over an
        inverse-temperature ladder spanning ``[temp_min, temp_max]`` to flatten
        the marginal distribution of U over that range. A single trajectory at
        ``temp0`` samples configurations across the whole range; reweight to any
        target temperature in the range with :func:`reweight_to_temperature`.

        Reference: Invernizzi, Piaggi & Parrinello, *Unified approach to enhanced
        sampling*, PRX 10, 041034 (2020).

        Parameters
        ----------
        temp_min, temp_max : float
            Lowest and highest temperature (K) of the expanded ensemble.
        n_temps : int
            Number of temperatures in the ladder (default 16). A few tens are
            enough; neighbouring canonical distributions only need to overlap.
        temp0 : float or None
            Reference (simulation) temperature in K. Defaults to the Force-level
            ``temperature``. Your integrator must run at this temperature. The
            bias vanishes when the ladder reduces to {temp0}.
        temps : list[float] or None
            Explicit temperature list (K); overrides ``temp_min/temp_max/n_temps``.
        pace : int
            ΔF-update stride in steps (default 500).
        spacing : {'geometric', 'uniform'}
            Ladder spacing (default 'geometric' for near-constant neighbour
            overlap).
        observation_steps : int
            Length of the unbiased window used to initialise free-energy
            offsets, in units of ``pace`` (default 100, like PLUMED's
            ``OBSERVATION_STEPS``: with pace=500 the bias starts after about 50,000
            steps).
        pressure : float, Quantity or None
            Barostat pressure in bar. When given, the bias acts on the enthalpy
            U + pV instead of U, which is what varies with temperature at
            constant pressure. Negligible at 1 bar; pass it at hundreds of bar.
            Leave None for constant volume.

        Returns
        -------
        (energy_cv, bias_index) : tuple[int, int]

        Notes
        -----
        The bias applies nothing during the observation window and records U
        every ``pace`` steps. It then initialises the free-energy offsets from
        the window mean ⟨U⟩ as ΔF_l = kT0·(β_l − β0)·⟨U⟩ (matching PLUMED's
        OPES_EXPANDED), so the bias depends on U − ⟨U⟩ rather than the energy
        zero. An unrelaxed structure has a much higher energy and would leave
        the bias ineffective for a long time. GLUED therefore extends the window
        until the energy stops drifting: the means of its last two quarters must
        agree within two standard deviations, and only those two quarters enter
        ⟨U⟩ (windows shorter than 8 are averaged without this test).
        Equilibrating before the run remains the better start.
        """
        if temps is not None:
            ladder = [float(_md(t)) for t in _md(temps)]
            if not ladder:
                raise ValueError("temps must be a non-empty list of temperatures")
        else:
            ladder = multithermal_temperature_ladder(
                temp_min, temp_max, n_temps, spacing=spacing)
        T0 = _md(temp0) if temp0 is not None else self._temperature
        if T0 is None:
            raise ValueError(
                "temp0 (reference/simulation temperature) is required; pass "
                "temp0=... or construct Force(temperature=...)")
        kT0   = _R_KJ * float(T0)
        betas = [1.0 / (_R_KJ * float(t)) for t in ladder]
        energy_cv = self.add_energy_cv()
        # params = [kT0, β_0, …, β_{N-1}] (+ [p] with the pressure flag set)
        params     = [kT0] + betas
        int_params = [_int(pace, "pace"), _int(observation_steps, "observation_steps"), 0]
        if pressure is not None:
            params.append(_pressure_md(pressure))
            int_params[2] = 1
        bias = self.addBias(_gp.GluedForce.BIAS_OPES_MULTITHERMAL,
                            [energy_cv], params, int_params)
        # Stash the configuration so reweighting can be done without re-deriving β0.
        self._multithermal = {
            'energy_cv': energy_cv, 'temp0': float(T0),
            'temps': ladder, 'bias': bias,
        }
        return energy_cv, bias

    def multithermal_uv(self, context, energy_cv=None):
        """Return ``(U, V)`` for the current positions of ``context``.

        U is the total potential energy CV value (kJ/mol) and V is the total applied
        bias energy (kJ/mol). Collect these every frame during a multithermal run and
        pass the arrays to :func:`reweight_to_temperature`. At constant pressure
        collect the box volume too
        (``context.getState().getPeriodicBoxVolume()``).

        ``energy_cv`` defaults to the CV index returned by :meth:`add_multithermal`.
        Assumes the multithermal bias is the only bias on this Force (so V is the
        multithermal bias); if you add other biases, track V yourself.
        """
        if energy_cv is None:
            if not hasattr(self, '_multithermal'):
                raise ValueError("no multithermal bias on this Force; pass energy_cv=")
            energy_cv = self._multithermal['energy_cv']
        # The values cached by the last step belong to the positions before it.
        context.getState(getEnergy=True)
        U = list(self.getLastCVValues(context))[energy_cv]
        V = self.getLastBias(context)
        return U, V


def reinitialize(context, preserveState=True):
    """``context.reinitialize(preserveState)`` that keeps the bias of GLUED forces.

    ``Context.reinitialize()`` is needed after adding a force to the System or changing
    particles. It builds every force anew, and OpenMM's ``preserveState`` covers positions,
    velocities and parameters but not the history of a bias (hills, kernels, running
    averages), which would silently start from zero.

    Raises an exception if a GLUED force was redefined in between, because the saved
    history then no longer fits it; the Context is usable, with an empty bias.
    """
    forces = [_gp.GluedForce.cast(force) for force in context.getSystem().getForces()]
    saved = [(force, force.getBiasState(context))
             for force in forces if force is not None] if preserveState else []
    context.reinitialize(preserveState)
    for force, state in saved:
        force.setBiasState(state, context)


# ======================================================================
# OPES multithermal: temperature ladder + reweighting (Stage 3)
# ======================================================================

def multithermal_temperature_ladder(temp_min, temp_max, n_temps, *,
                                     spacing='geometric'):
    """Build a temperature ladder (K) for OPES multithermal.

    Parameters
    ----------
    temp_min, temp_max : float  Range endpoints (K), inclusive.
    n_temps : int               Number of temperatures (>= 1).
    spacing : {'geometric', 'uniform'}
        'geometric' (default): ``T_k = temp_min·(temp_max/temp_min)**(k/(n-1))``,
        giving a constant ratio between neighbours and near-uniform overlap of
        the canonical distributions.
        'uniform': linear in temperature.
    """
    n = _int(n_temps, "n_temps")
    temp_min, temp_max = float(_md(temp_min)), float(_md(temp_max))
    if n < 1:
        raise ValueError("n_temps must be >= 1")
    if temp_min <= 0 or temp_max <= 0:
        raise ValueError("temperatures must be positive")
    if n == 1:
        return [float(temp_min)]
    if spacing == 'geometric':
        ratio = (temp_max / temp_min) ** (1.0 / (n - 1))
        return [float(temp_min) * ratio ** k for k in range(n)]
    if spacing == 'uniform':
        return [float(temp_min) + (temp_max - temp_min) * k / (n - 1)
                for k in range(n)]
    raise ValueError(f"spacing must be 'geometric' or 'uniform', got {spacing!r}")


def _pressure_md(pressure):
    """Pressure in kJ/mol/nm³ from a number in bar or a Quantity."""
    if _unit.is_quantity(pressure):
        return float(pressure.value_in_unit(_unit.bar)) * _BAR
    return float(pressure) * _BAR


def multithermal_log_weights(potential_energy, bias, temp0, temp_target,
                             kB=_R_KJ, *, pressure=None, volume=None):
    """Per-frame log reweighting weights from temp0 to temp_target.

    ``log w_i = β0·V_i − (β′ − β0)·(U_i + p·Vol_i)``  with β0 = 1/(kB·temp0),
    β′ = 1/(kB·temp_target). U is the (unbiased) potential energy CV value and V is
    the applied multithermal bias for each frame (see :meth:`Force.multithermal_uv`).

    For a run at constant pressure give ``pressure`` (bar) and the box ``volume``
    (nm³) of every frame. The term p·Vol does not depend on whether the bias was
    built with a pressure; without it the result belongs to a pressure that changes
    with the temperature, p·T_target/T_0. That is harmless at 1 bar and wrong at
    hundreds of bar.

    Returns a NumPy array of unnormalised log-weights.
    """
    import numpy as np
    U = _series(potential_energy)
    V = _series(bias)
    temp0, temp_target = float(_md(temp0)), float(_md(temp_target))
    if (pressure is None) != (volume is None):
        raise ValueError("pressure and volume must be given together")
    if U.ndim != 1 or U.size == 0 or V.shape != U.shape:
        raise ValueError("energy and bias must be nonempty one-dimensional arrays "
                         "of the same length")
    if not (np.isfinite(U).all() and np.isfinite(V).all()):
        raise ValueError("energy and bias must be finite")
    if any(not np.isfinite(t) or t <= 0 for t in (temp0, temp_target, kB)):
        raise ValueError("temperatures and kB must be finite and positive")
    beta0 = 1.0 / (kB * float(temp0))
    betap = 1.0 / (kB * float(temp_target))
    if pressure is not None:
        volume = _series(volume)
        if volume.shape != U.shape or not np.isfinite(volume).all():
            raise ValueError("volume must be finite and match the sample shape")
        U = U + _pressure_md(pressure) * volume
    return beta0 * V - (betap - beta0) * U


def kish_ess(log_weights):
    """Kish effective sample size ``(Σw)²/Σw²`` from log-weights (stable).

    Ranges from 1 (one frame dominates) to N (uniform weights). A healthy
    reweighting keeps ESS a sizeable fraction of N.
    """
    import numpy as np
    lw = np.asarray(log_weights, dtype=float)
    if lw.ndim != 1 or lw.size == 0 or not np.isfinite(lw).all():
        raise ValueError("log weights must be a nonempty finite one-dimensional array")
    lw = lw - np.max(lw)
    w = np.exp(lw)
    return float(w.sum() ** 2 / np.sum(w * w))


def reweight_to_temperature(potential_energy, bias, temp0, temp_target,
                            observable=None, kB=_R_KJ, *, pressure=None, volume=None):
    """Reweight multithermal samples from temp0 to temp_target.

    Parameters
    ----------
    potential_energy, bias : sequence[float]
        Per-frame U and V (kJ/mol). See :meth:`Force.multithermal_uv`.
    temp0 : float        Simulation (reference) temperature (K).
    temp_target : float  Temperature to reweight to (K), within the ladder range.
    observable : sequence[float] or None
        Per-frame values of an observable to average. If None, just return the
        normalised weights.
    pressure, volume : float (bar) and sequence[float] (nm³), or None
        Barostat pressure and per-frame box volume of a run at constant pressure;
        see :func:`multithermal_log_weights`.

    Returns
    -------
    (weights, ess)         if ``observable`` is None
    (weighted_mean, ess)   otherwise
        ``weights`` are normalised (sum to 1); ``ess`` is the Kish effective
        sample size.
    """
    import numpy as np
    log_w = multithermal_log_weights(potential_energy, bias, temp0, temp_target, kB,
                                     pressure=pressure, volume=volume)
    lw = log_w - np.max(log_w)
    w = np.exp(lw)
    w /= w.sum()
    ess = float(1.0 / np.sum(w * w))
    if observable is None:
        return w, ess
    obs = _series(observable)
    if obs.shape != w.shape or not np.isfinite(obs).all():
        raise ValueError("observable must be finite and match the sample shape")
    return float(np.sum(w * obs)), ess
