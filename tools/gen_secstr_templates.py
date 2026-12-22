#!/usr/bin/env python3
"""
gen_secstr_templates.py — Generate secondary structure reference templates.

Alpha helix: built from ideal geometry.
  - Engh & Huber (1991) Acta Cryst. A47:392 — ideal bond geometry
  - Pauling & Corey (1951) Proc. Natl. Acad. Sci. — backbone dihedrals
  - NERF algorithm, Parsons et al. (2005) J. Comput. Chem. 26:1063

Beta sheets: averaged from crystal structures. A pair of ideal, untwisted strands
is not a usable reference, because what identifies a sheet window is how the two
strands are paired: which residues face each other, which carbonyl points at which
amide, and the twist. This script therefore collects every pair of three-residue
strands with the defining hydrogen-bond pattern from a set of high-resolution PDB
entries (PDB coordinate files are in the public domain, CC0) and averages them after
optimal superposition.

  Antiparallel (strands a = i,i+1,i+2 and b = j,j+1,j+2, running in opposite
  directions): residue i pairs with j+2 and i+2 with j, both through two hydrogen
  bonds (N-H..O and O..H-N); the central pair i+1/j+1 is not hydrogen-bonded.
      N(i)..O(j+2)  N(j+2)..O(i)  N(i+2)..O(j)  N(j)..O(i+2)
  Parallel (strands running in the same direction): residue j+1 is bonded to both
  neighbours i and i+2 of the opposite residue.
      N(j+1)..O(i)  N(i+2)..O(j+1)
  The strands of a parallel pair are not equivalent, so there are two references:
  the second one is the first with the two strands exchanged.

Usage:
  python tools/gen_secstr_templates.py PDB_DIR [--download]

PDB_DIR must hold the entries listed in SHEET_PDB_IDS as <ID>.pdb; --download fetches
missing ones from files.rcsb.org.

Atom order per residue: N, CA, CB, C, O  (5 atoms × 6 residues = 30 per window).
Glycine has no CB, so windows with a glycine are not used for the averages.
Output: C++ float literals (nm, centred to origin) for CommonGluedKernels.cpp and
the same tables for tests/test_cv_secondary_structure.py.
"""

import argparse
import glob
import os
import re
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Engh & Huber (1991) ideal bond lengths (Angstroms) and angles (radians)
# ---------------------------------------------------------------------------
B_NC   = 1.329   # peptide bond C(i-1)-N(i)
B_NCA  = 1.458   # N-CA
B_CAC  = 1.525   # CA-C
B_CO   = 1.229   # C=O
B_CACB = 1.521   # CA-CB

A_CNC   = np.radians(121.7)   # bond angle at N: C-N-CA
A_NCAC  = np.radians(111.2)   # bond angle at CA: N-CA-C  (tau)
A_CACN  = np.radians(116.2)   # bond angle at C: CA-C-N
A_CACO  = np.radians(120.8)   # bond angle at C: CA-C=O
A_NCACB = np.radians(110.5)   # bond angle at CA: N-CA-CB


def nerf(A, B, C, d, theta, phi):
    """
    Place D given chain A-B-C-D.
    |CD|=d, angle(BCD)=theta, dihedral(ABCD)=phi.
    Parsons et al. (2005) eq. (2).
    """
    bc = C - B
    bc = bc / np.linalg.norm(bc)
    ba = A - B
    ba_perp = ba - np.dot(ba, bc) * bc
    n_perp = np.linalg.norm(ba_perp)
    if n_perp < 1e-10:
        perp = np.array([1.0, 0.0, 0.0]) if abs(bc[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ba_perp = perp - np.dot(perp, bc) * bc
    n = ba_perp / np.linalg.norm(ba_perp)
    m = np.cross(bc, n)
    return C + d * (-np.cos(theta) * bc
                    + np.sin(theta) * np.cos(phi) * n
                    + np.sin(theta) * np.sin(phi) * m)


def build_strand(n_res, phi_deg, psi_deg, omega_deg=180.0):
    """
    Build an n_res-residue backbone using ideal Engh & Huber geometry
    and Pauling & Corey (1951) backbone dihedral angles.

    Returns five lists of np.array([x,y,z]) in Angstroms:
      N_pos, CA_pos, CB_pos, C_pos, O_pos  (each length n_res)
    """
    phi   = np.radians(phi_deg)
    psi   = np.radians(psi_deg)
    omega = np.radians(omega_deg)

    N_pos  = [None] * n_res
    CA_pos = [None] * n_res
    C_pos  = [None] * n_res
    CB_pos = [None] * n_res
    O_pos  = [None] * n_res

    # --- seed the first residue ---
    # N1 at the origin; CA1 along +x; C1 in the xy-plane.
    N_pos[0]  = np.array([0.0, 0.0, 0.0])
    CA_pos[0] = np.array([B_NCA, 0.0, 0.0])
    # Angle N-CA-C = A_NCAC at CA1: C1 is in the +y half-plane.
    C_pos[0]  = CA_pos[0] + B_CAC * np.array(
        [-np.cos(A_NCAC), np.sin(A_NCAC), 0.0])

    # --- extend backbone, residue by residue ---
    for i in range(1, n_res):
        pN  = N_pos[i-1];  pCA = CA_pos[i-1];  pC = C_pos[i-1]
        # N_i: dihedral(N_{i-1}-CA_{i-1}-C_{i-1}-N_i) = psi
        N_pos[i]  = nerf(pN,  pCA, pC,   B_NC,   A_CACN,  psi)
        # CA_i: dihedral(CA_{i-1}-C_{i-1}-N_i-CA_i) = omega
        CA_pos[i] = nerf(pCA, pC,  N_pos[i],  B_NCA,  A_CNC,   omega)
        # C_i: dihedral(C_{i-1}-N_i-CA_i-C_i) = phi
        C_pos[i]  = nerf(pC,  N_pos[i], CA_pos[i], B_CAC,  A_NCAC,  phi)

    # --- CB (L-amino-acid gauche-minus placement) ---
    # dihedral(C_i - N_i - CA_i - CB_i) = -120°  (staggered g- rotamer)
    phi_CB = np.radians(-120.0)
    for i in range(n_res):
        CB_pos[i] = nerf(C_pos[i], N_pos[i], CA_pos[i],
                         B_CACB, A_NCACB, phi_CB)

    # --- O (carbonyl, trans-peptide plane) ---
    # dihedral(N_i - CA_i - C_i - O_i) = psi + 180°
    phi_O = psi + np.pi
    for i in range(n_res):
        O_pos[i] = nerf(N_pos[i], CA_pos[i], C_pos[i],
                        B_CO, A_CACO, phi_O)

    return N_pos, CA_pos, CB_pos, C_pos, O_pos


def interleave(N, CA, CB, C, O):
    """Return flat list of atoms in per-residue order: N,CA,CB,C,O."""
    atoms = []
    for i in range(len(N)):
        atoms.extend([N[i], CA[i], CB[i], C[i], O[i]])
    return atoms


def centroid(atoms):
    n = len(atoms)
    return np.array([sum(a[k] for a in atoms) / n for k in range(3)])


def centre_and_nm(atoms_ang):
    """Subtract centroid and convert Angstroms → nm."""
    c = centroid(atoms_ang)
    return [(a - c) / 10.0 for a in atoms_ang]


# ---------------------------------------------------------------------------
# Beta sheets: averages over crystal structures
# ---------------------------------------------------------------------------
SHEET_PDB_IDS = """
1AKE 1AMM 1BKR 1CSP 1CZF 1EDG 1FLV 1FNA 1GCI 1HOE 1IFC 1IGD 1JBC 1LAM
1NLS 1PGB 1PLC 1QYS 1RCF 1SHG 1TEN 1THW 1TTA 1UBQ 1WIT 1XNB 1YPI 2CTX
2PTN 2RHE 3CHY 3LZT 4FXN 5P21
""".split()

BACKBONE = ("N", "CA", "CB", "C", "O")
MAX_RESOLUTION = 2.0        # Angstroms
HBOND = (2.5, 3.4)          # N..O distance range counted as a hydrogen bond, Angstroms
BOND_CUTOFF = 1.7           # template pairs closer than this are covalently bonded


def read_first_chain(path):
    """{residue number: {atom name: xyz}} for the first protein chain of a PDB file.

    Only one chain is used, because the copies in an asymmetric unit are not
    independent observations. Returns None when the entry has no resolution or
    a resolution worse than MAX_RESOLUTION.
    """
    with open(path) as fh:
        text = fh.read()
    m = re.search(r"REMARK   2 RESOLUTION\.\s+([\d.]+)", text)
    if m is None or float(m.group(1)) > MAX_RESOLUTION:
        return None
    chains = {}
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if (line.startswith("ATOM") and line[16] in " A" and line[26] == " "
                and line[12:16].strip() in BACKBONE):
            chains.setdefault(line[21], {}).setdefault(int(line[22:26]), {})[
                line[12:16].strip()] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    return chains[sorted(chains)[0]] if chains else None


def three_residue_strands(residues):
    """All runs of three bonded residues with complete backbones: (first residue, 15x3)."""
    full = {r: np.array([atoms[a] for a in BACKBONE])
            for r, atoms in residues.items() if all(a in atoms for a in BACKBONE)}

    def bonded(r):
        return (r in full and r + 1 in full
                and np.linalg.norm(full[r][3] - full[r + 1][0]) < 1.5)

    return [(r, np.concatenate([full[r], full[r + 1], full[r + 2]]))
            for r in sorted(full) if bonded(r) and bonded(r + 1)]


def sheet_windows(pdb_dir):
    """Strand pairs with the antiparallel and with the parallel hydrogen-bond pattern."""
    anti, para = [], []
    for path in sorted(glob.glob(os.path.join(pdb_dir, "*.pdb"))):
        residues = read_first_chain(path)
        strands = three_residue_strands(residues) if residues else []
        if not strands:
            continue
        first = [r for r, _ in strands]
        X = np.array([x for _, x in strands])
        N, O, CA = X[:, [0, 5, 10]], X[:, [4, 9, 14]], X[:, [1, 6, 11]]
        # no[a, b, p, q]: N of residue p of strand a to O of residue q of strand b
        no = np.linalg.norm(N[:, None, :, None] - O[None, :, None, :], axis=-1)
        hb = (no > HBOND[0]) & (no < HBOND[1])
        for a in range(len(X)):
            for b in range(len(X)):
                if abs(first[a] - first[b]) < 4:
                    continue
                # Both strand orders are kept, which makes the average symmetric
                # under exchange of the two (equivalent) strands.
                if hb[a, b, 0, 2] and hb[b, a, 2, 0] and hb[a, b, 2, 0] and hb[b, a, 0, 2]:
                    anti.append(np.concatenate([X[a], X[b]]))
                if (hb[b, a, 1, 0] and hb[a, b, 2, 1]
                        and np.linalg.norm(CA[a, 0] - CA[b, 0]) < 6.5
                        and np.linalg.norm(CA[a, 2] - CA[b, 2]) < 6.5):
                    para.append(np.concatenate([X[a], X[b]]))
    return np.array(anti), np.array(para)


def superpose(x, y):
    """x moved onto y (centred) by the optimal proper rotation (Kabsch)."""
    a, b = x - x.mean(0), y - y.mean(0)
    U, _, Vt = np.linalg.svd(a.T @ b)
    return a @ U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def average_structure(windows):
    mean = windows[0] - windows[0].mean(0)
    for _ in range(200):
        new = np.mean([superpose(w, mean) for w in windows], axis=0)
        new -= new.mean(0)
        converged = np.abs(new - mean).max() < 1e-10
        mean = new
        if converged:
            break
    return mean


def drmsd(x, ref):
    i, j = np.triu_indices(len(ref), 1)
    d_ref = np.linalg.norm(ref[i] - ref[j], axis=1)
    keep = d_ref > BOND_CUTOFF
    d = np.linalg.norm(x[i] - x[j], axis=1)
    return np.sqrt(((d - d_ref)[keep] ** 2).mean())


def sheet_template(windows, label):
    """Average of the windows; windows further than 1 Angstrom from it are left out."""
    mean = average_structure(windows)
    kept = windows[np.array([drmsd(w, mean) for w in windows]) < 1.0]
    mean = average_structure(kept)
    # principal axes as coordinate axes, so the tables do not depend on the first window
    _, _, Vt = np.linalg.svd(mean, full_matrices=False)
    Vt[2] *= np.sign(np.linalg.det(Vt))
    mean = mean @ Vt.T
    dev = np.array([drmsd(w, mean) for w in kept])
    print(f"# {label}: {len(kept)} of {len(windows)} windows, distance RMSD to the average "
          f"{np.median(dev):.2f} A median, {dev.max():.2f} A maximum", file=sys.stderr)
    return mean


def build_sheets(pdb_dir):
    """(antiparallel, parallel 1, parallel 2) as lists of 30 centred points in nm."""
    anti, para = sheet_windows(pdb_dir)
    if len(anti) < 50 or len(para) < 50:
        sys.exit(f"only {len(anti)} antiparallel and {len(para)} parallel windows found in "
                 f"{pdb_dir}; are all the entries of SHEET_PDB_IDS there?")
    antibeta = sheet_template(anti, "antiparallel (each pair counted in both strand orders)")
    parabeta1 = sheet_template(para, "parallel")
    parabeta2 = np.concatenate([parabeta1[15:], parabeta1[:15]])
    return tuple(centre_and_nm(list(t)) for t in (antibeta, parabeta1, parabeta2))


def download_missing(pdb_dir):
    from urllib.request import urlretrieve
    os.makedirs(pdb_dir, exist_ok=True)
    for pdb_id in SHEET_PDB_IDS:
        path = os.path.join(pdb_dir, pdb_id + ".pdb")
        if not os.path.exists(path):
            urlretrieve(f"https://files.rcsb.org/download/{pdb_id}.pdb", path)


# ---------------------------------------------------------------------------
# Format output
# ---------------------------------------------------------------------------
def fmt_cpp(atoms, varx, vary, varz, label):
    lines = [f" // {label}"]
    for i, a in enumerate(atoms):
        lines.append(
            f" {varx}[{i:2d}]={a[0]:.6f}f; {vary}[{i:2d}]={a[1]:.6f}f; {varz}[{i:2d}]={a[2]:.6f}f;"
        )
    return "\n".join(lines)


def fmt_python(atoms, name):
    lines = [f"{name} = ["]
    for i, a in enumerate(atoms):
        comma = "," if i < len(atoms) - 1 else ""
        lines.append(f"    [{a[0]:12.6f}, {a[1]:12.6f}, {a[2]:12.6f}]{comma}")
    lines.append("]")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate the secondary structure templates.")
    ap.add_argument("pdb_dir", help="directory with the PDB entries of SHEET_PDB_IDS")
    ap.add_argument("--download", action="store_true", help="fetch missing entries from RCSB")
    args = ap.parse_args()
    if args.download:
        download_missing(args.pdb_dir)

    # Alpha helix: 6 consecutive residues, phi=-57, psi=-47 (Pauling & Corey 1951)
    alpha = centre_and_nm(interleave(*build_strand(6, -57.0, -47.0)))
    antibeta, parabeta1, parabeta2 = build_sheets(args.pdb_dir)

    print("// ---- C++ (platforms/common/src/CommonGluedKernels.cpp) ----")
    print(fmt_cpp(alpha, "tx1", "ty1", "tz1", "Alpha helix"))
    print()
    print(fmt_cpp(antibeta, "tx1", "ty1", "tz1", "Antiparallel beta sheet"))
    print()
    print(fmt_cpp(parabeta1, "tx1", "ty1", "tz1", "Parallel beta sheet, reference 1"))
    print()
    print(fmt_cpp(parabeta2, "tx2", "ty2", "tz2", "Parallel beta sheet, reference 2"))
    print()
    print("# ---- Python (tests/test_cv_secondary_structure.py) ----")
    for atoms, name in ((alpha, "ALPHA_TEMPLATE"), (antibeta, "ANTIBETA_TEMPLATE"),
                        (parabeta1, "PARABETA_TEMPLATE1"), (parabeta2, "PARABETA_TEMPLATE2")):
        print(fmt_python(atoms, name))
