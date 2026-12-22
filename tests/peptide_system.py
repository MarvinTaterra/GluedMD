"""Solvated ACE-ALA-ALA-NME for the end-to-end tests.

If the CHARMM-GUI export the tests were first written for lies in ``adp/`` next to
``tests/`` (CHARMM36m, not distributed with the repository), it is used.  Otherwise the
same molecule is built here from internal coordinates and solvated with the force field
files that come with OpenMM (Amber14, TIP3P).  Box (2.9 nm), cutoff, constraints and the
order of the peptide atoms are the same, so the atom indices in the tests hold for both.
"""
import functools
import math
import os
import sys

import numpy as np
import openmm as mm
from openmm import app, unit

CHARMM_GUI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "adp", "charmm-gui-7782503285", "openmm")
_OPTIONS = dict(nonbondedMethod=app.PME, nonbondedCutoff=1.2 * unit.nanometer,
                constraints=app.HBonds, ewaldErrorTolerance=0.0005)


def _place(a, b, c, length, angle, torsion):
    """Point d with |cd| = length (nm), angle bcd and torsion abcd (degrees)."""
    angle, torsion = math.radians(angle), math.radians(torsion)
    bc = (c - b) / np.linalg.norm(c - b)
    normal = np.cross(b - a, bc)
    normal /= np.linalg.norm(normal)
    return c + length * (-math.cos(angle) * bc
                         + math.sin(angle) * (math.cos(torsion) * np.cross(normal, bc)
                                              + math.sin(torsion) * normal))


def _heavy_atoms(phi=-80.0, psi=80.0):
    topology = app.Topology()
    chain = topology.addChain()
    positions = []

    def residue(name, atoms):
        res = topology.addResidue(name, chain)
        for atom, xyz in atoms:
            topology.addAtom(atom, app.Element.getBySymbol(atom[0]), res)
            positions.append(xyz)

    ch3 = np.zeros(3)
    c = np.array([0.1522, 0.0, 0.0])
    towards_n = np.array([math.cos(math.radians(63.4)), math.sin(math.radians(63.4)), 0.0])
    n = c + 0.1335 * towards_n
    towards_o = np.array([1.0, 0.0, 0.0]) - towards_n      # in the plane, away from CH3 and N
    residue("ACE", [("CH3", ch3), ("C", c),
                    ("O", c + 0.1229 * towards_o / np.linalg.norm(towards_o))])
    previous_ca, previous_c = ch3, c
    for _ in range(2):
        ca = _place(previous_ca, previous_c, n, 0.1449, 121.9, 180.0)
        c = _place(previous_c, n, ca, 0.1522, 111.0, phi)
        next_n = _place(n, ca, c, 0.1335, 116.6, psi)
        residue("ALA", [("N", n), ("CA", ca),
                        ("CB", _place(previous_c, n, ca, 0.1526, 109.7, phi - 122.0)),
                        ("C", c), ("O", _place(n, ca, c, 0.1229, 120.4, psi + 180.0))])
        previous_ca, previous_c, n = ca, c, next_n
    residue("NME", [("N", n), ("C", _place(previous_ca, previous_c, n, 0.1449, 121.9, 180.0))])
    topology.createStandardBonds()
    return topology, np.array(positions) * unit.nanometer


def _from_openmm():
    forcefield = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
    topology, positions = _heavy_atoms()
    modeller = app.Modeller(topology, positions)
    platform = mm.Platform.getPlatformByName("Reference")
    modeller.addHydrogens(forcefield, platform=platform)
    modeller.addSolvent(forcefield, model="tip3p", boxSize=mm.Vec3(2.9, 2.9, 2.9) * unit.nanometer)
    system = forcefield.createSystem(modeller.topology, **_OPTIONS)
    return system, modeller.positions


def _from_charmm_gui():
    previous = os.getcwd()
    sys.path.insert(0, CHARMM_GUI)
    os.chdir(CHARMM_GUI)                    # toppar.str holds relative paths
    try:
        from omm_readparams import read_box, read_crd, read_params, read_top
        from omm_vfswitch import vfswitch
        psf = read_box(read_top("step3_input.psf"), "sysinfo.dat")
        system = psf.createSystem(read_params("toppar.str"), **_OPTIONS)
        system = vfswitch(system, psf, type("Input", (), {"r_on": 1.0, "r_off": 1.2})())
        return system, read_crd("step3_input.crd").positions
    finally:
        os.chdir(previous)


@functools.lru_cache(maxsize=None)
def load():
    """Return (XML of the System without any GLUED force, starting positions)."""
    source = _from_charmm_gui if os.path.isdir(CHARMM_GUI) else _from_openmm
    system, positions = source()
    return mm.XmlSerializer.serialize(system), positions
