"""
prep_receptor.py
----------------
Universal PDB structure downloader, cleaner, native ligand extractor,
multi-chain combination generator, and dual-charge receptor preparer
(Kollman and Gasteiger partial charges with explicit 3D polar hydrogens).
100% pure Python (BioPython + RDKit + Meeko) with zero external CLI dependencies.
"""

import json
import itertools
import urllib.request
from pathlib import Path
import numpy as np
from Bio.PDB import PDBParser, PDBIO, Select
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from meeko import MoleculePreparation, PDBQTWriterLegacy

RDLogger.DisableLog("rdApp.*")

WATERS = {"HOH", "WAT", "H2O", "DOD"}
CRYSTAL_ADDITIVES = {
    "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "PG4", "MPD", "TRS", "MES",
    "EPE", "CIT", "ACT", "ACY", "FMT", "DMS", "BME", "DTT", "CL", "NA",
    "K", "BR", "IOD", "F", "UNX", "UNL", "ACE", "NME", "NH2", "IMD", "TAR",
}
RECEPTOR_METAL_IONS = {"ZN", "MG", "MN", "CA", "FE", "FE2", "CU", "CO", "NI"}

AROMATIC_RESIDUE_ATOMS = {
    ("PHE", "CG"), ("PHE", "CD1"), ("PHE", "CD2"), ("PHE", "CE1"), ("PHE", "CE2"), ("PHE", "CZ"),
    ("TYR", "CG"), ("TYR", "CD1"), ("TYR", "CD2"), ("TYR", "CE1"), ("TYR", "CE2"), ("TYR", "CZ"),
    ("TRP", "CG"), ("TRP", "CD1"), ("TRP", "CD2"), ("TRP", "CE2"), ("TRP", "CE3"), ("TRP", "CZ2"), ("TRP", "CZ3"), ("TRP", "CH2"),
    ("HIS", "CG"), ("HIS", "CD2"), ("HIS", "CE1"),
}

# Standard united-atom Kollman partial charges for protein residues (backbone + side chains)
KOLLMAN_CHARGES = {
    # Backbone
    ("BACKBONE", "N"): -0.463, ("BACKBONE", "HN"): 0.252, ("BACKBONE", "H"): 0.252,
    ("BACKBONE", "CA"): 0.035, ("BACKBONE", "C"): 0.616, ("BACKBONE", "O"): -0.504,
    ("PRO", "N"): -0.254, ("PRO", "CA"): 0.015, ("PRO", "CB"): 0.018, ("PRO", "CG"): 0.012, ("PRO", "CD"): 0.025,
    # Apolar / aliphatic / aromatic side chains
    ("ALA", "CB"): -0.098,
    ("VAL", "CB"): -0.012, ("VAL", "CG1"): -0.085, ("VAL", "CG2"): -0.085,
    ("LEU", "CB"): -0.052, ("LEU", "CG"): -0.015, ("LEU", "CD1"): -0.085, ("LEU", "CD2"): -0.085,
    ("ILE", "CB"): -0.012, ("ILE", "CG1"): -0.052, ("ILE", "CG2"): -0.085, ("ILE", "CD1"): -0.085,
    ("MET", "CB"): -0.035, ("MET", "CG"): 0.042, ("MET", "SD"): -0.273, ("MET", "CE"): 0.056,
    ("PHE", "CB"): -0.032, ("PHE", "CG"): -0.002, ("PHE", "CD1"): -0.002, ("PHE", "CD2"): -0.002,
    ("PHE", "CE1"): -0.002, ("PHE", "CE2"): -0.002, ("PHE", "CZ"): -0.002,
    # Polar uncharged side chains
    ("SER", "CB"): 0.145, ("SER", "OG"): -0.550, ("SER", "HG"): 0.317,
    ("THR", "CB"): 0.165, ("THR", "OG1"): -0.556, ("THR", "HG1"): 0.310, ("THR", "CG2"): -0.068,
    ("TYR", "CB"): -0.032, ("TYR", "CG"): -0.002, ("TYR", "CD1"): -0.002, ("TYR", "CD2"): -0.002,
    ("TYR", "CE1"): -0.035, ("TYR", "CE2"): -0.035, ("TYR", "CZ"): 0.235, ("TYR", "OH"): -0.532, ("TYR", "HH"): 0.326,
    ("CYS", "CB"): 0.048, ("CYS", "SG"): -0.335, ("CYS", "HG"): 0.199,
    ("TRP", "CB"): -0.032, ("TRP", "CG"): -0.025, ("TRP", "CD1"): 0.052, ("TRP", "CD2"): 0.015,
    ("TRP", "NE1"): -0.365, ("TRP", "HE1"): 0.275, ("TRP", "CE2"): 0.065, ("TRP", "CE3"): -0.015,
    ("TRP", "CZ2"): -0.015, ("TRP", "CZ3"): -0.015, ("TRP", "CH2"): -0.015,
    ("HIS", "CB"): 0.018, ("HIS", "CG"): 0.065, ("HIS", "ND1"): -0.382, ("HIS", "HD1"): 0.268,
    ("HIS", "CD2"): 0.045, ("HIS", "CE1"): 0.145, ("HIS", "NE2"): -0.242, ("HIS", "HE2"): 0.245,
    ("ASN", "CB"): -0.028, ("ASN", "CG"): 0.568, ("ASN", "OD1"): -0.472,
    ("ASN", "ND2"): -0.688, ("ASN", "HD21"): 0.266, ("ASN", "HD22"): 0.266,
    ("GLN", "CB"): -0.035, ("GLN", "CG"): -0.028, ("GLN", "CD"): 0.568, ("GLN", "OE1"): -0.472,
    ("GLN", "NE2"): -0.688, ("GLN", "HE21"): 0.266, ("GLN", "HE22"): 0.266,
    # Charged side chains
    ("ASP", "CB"): -0.095, ("ASP", "CG"): 0.650, ("ASP", "OD1"): -0.821, ("ASP", "OD2"): -0.821,
    ("GLU", "CB"): -0.035, ("GLU", "CG"): -0.095, ("GLU", "CD"): 0.650, ("GLU", "OE1"): -0.821, ("GLU", "OE2"): -0.821,
    ("LYS", "CB"): -0.025, ("LYS", "CG"): -0.015, ("LYS", "CD"): 0.012, ("LYS", "CE"): 0.218,
    ("LYS", "NZ"): -0.272, ("LYS", "HZ1"): 0.331, ("LYS", "HZ2"): 0.331, ("LYS", "HZ3"): 0.331,
    ("ARG", "CB"): -0.025, ("ARG", "CG"): -0.015, ("ARG", "CD"): 0.145,
    ("ARG", "NE"): -0.415, ("ARG", "HE"): 0.275, ("ARG", "CZ"): 0.648,
    ("ARG", "NH1"): -0.585, ("ARG", "HH11"): 0.342, ("ARG", "HH12"): 0.342,
    ("ARG", "NH2"): -0.585, ("ARG", "HH21"): 0.342, ("ARG", "HH22"): 0.342,
    # Metal ions
    ("ZN", "ZN"): 2.000, ("MG", "MG"): 2.000, ("CA", "CA"): 2.000,
    ("MN", "MN"): 2.000, ("FE", "FE"): 2.000, ("FE2", "FE"): 2.000, ("CU", "CU"): 2.000,
}


def _build_gasteiger_residue_table() -> dict[tuple[str, str], float]:
    """
    Compute united-atom Gasteiger-Marsili partial charges for all 20 standard amino acids
    using N-acetyl / N-methylamide capped residue templates in RDKit. Nonpolar H charges
    are summed onto their parent carbon atoms while polar hydrogens retain explicit charges.
    """
    # Capped dipeptide SMILES: CH3-C(=O)-[NH-CH(R)-C(=O)]-NH-CH3
    # Atom indices inside the central residue are mapped cleanly by substructure/canonical order
    capped_templates = {
        "GLY": ("CC(=O)NCC(=O)NC", ["N", "CA", "C", "O"]),
        "ALA": ("CC(=O)NC(C)C(=O)NC", ["N", "CA", "CB", "C", "O"]),
        "VAL": ("CC(=O)NC(C(C)C)C(=O)NC", ["N", "CA", "CB", "CG1", "CG2", "C", "O"]),
        "LEU": ("CC(=O)NC(CC(C)C)C(=O)NC", ["N", "CA", "CB", "CG", "CD1", "CD2", "C", "O"]),
        "ILE": ("CC(=O)NC(C(C)CC)C(=O)NC", ["N", "CA", "CB", "CG2", "CG1", "CD1", "C", "O"]),
        "PRO": ("CC(=O)N1CCCC1C(=O)NC", ["N", "CD", "CG", "CB", "CA", "C", "O"]),
        "PHE": ("CC(=O)NC(Cc1ccccc1)C(=O)NC", ["N", "CA", "CB", "CG", "CD1", "CE1", "CZ", "CE2", "CD2", "C", "O"]),
        "TYR": ("CC(=O)NC(Cc1ccc(O)cc1)C(=O)NC", ["N", "CA", "CB", "CG", "CD1", "CE1", "CZ", "OH", "CE2", "CD2", "C", "O"]),
        "TRP": ("CC(=O)NC(Cc1c[nH]c2ccccc12)C(=O)NC", ["N", "CA", "CB", "CG", "CD1", "NE1", "CE2", "CZ2", "CH2", "CZ3", "CE3", "CD2", "C", "O"]),
        "SER": ("CC(=O)NC(CO)C(=O)NC", ["N", "CA", "CB", "OG", "C", "O"]),
        "THR": ("CC(=O)NC(C(O)C)C(=O)NC", ["N", "CA", "CB", "OG1", "CG2", "C", "O"]),
        "CYS": ("CC(=O)NC(CS)C(=O)NC", ["N", "CA", "CB", "SG", "C", "O"]),
        "MET": ("CC(=O)NC(CCSC)C(=O)NC", ["N", "CA", "CB", "CG", "SD", "CE", "C", "O"]),
        "ASN": ("CC(=O)NC(CC(=O)N)C(=O)NC", ["N", "CA", "CB", "CG", "OD1", "ND2", "C", "O"]),
        "GLN": ("CC(=O)NC(CCC(=O)N)C(=O)NC", ["N", "CA", "CB", "CG", "CD", "OE1", "NE2", "C", "O"]),
        "ASP": ("CC(=O)NC(CC(=O)[O-])C(=O)NC", ["N", "CA", "CB", "CG", "OD1", "OD2", "C", "O"]),
        "GLU": ("CC(=O)NC(CCC(=O)[O-])C(=O)NC", ["N", "CA", "CB", "CG", "CD", "OE1", "OE2", "C", "O"]),
        "LYS": ("CC(=O)NC(CCCC[NH3+])C(=O)NC", ["N", "CA", "CB", "CG", "CD", "CE", "NZ", "C", "O"]),
        "ARG": ("CC(=O)NC(CCCNC(=[NH2+])N)C(=O)NC", ["N", "CA", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2", "C", "O"]),
        "HIS": ("CC(=O)NC(Cc1c[nH]cn1)C(=O)NC", ["N", "CA", "CB", "CG", "CD2", "NE2", "CE1", "ND1", "C", "O"]),
    }

    polar_h_map = {
        ("BACKBONE", "N"): ["HN"],
        ("SER", "OG"): ["HG"],
        ("THR", "OG1"): ["HG1"],
        ("TYR", "OH"): ["HH"],
        ("CYS", "SG"): ["HG"],
        ("TRP", "NE1"): ["HE1"],
        ("HIS", "ND1"): ["HD1"],
        ("HIS", "NE2"): ["HE2"],
        ("ASN", "ND2"): ["HD21", "HD22"],
        ("GLN", "NE2"): ["HE21", "HE22"],
        ("LYS", "NZ"): ["HZ1", "HZ2", "HZ3"],
        ("ARG", "NE"): ["HE"],
        ("ARG", "NH1"): ["HH11", "HH12"],
        ("ARG", "NH2"): ["HH21", "HH22"],
    }

    table: dict[tuple[str, str], float] = {
        ("ZN", "ZN"): 2.000, ("MG", "MG"): 2.000, ("CA", "CA"): 2.000,
        ("MN", "MN"): 2.000, ("FE", "FE"): 2.000, ("FE2", "FE"): 2.000, ("CU", "CU"): 2.000,
    }
    backbone_samples: dict[str, list[float]] = {"N": [], "HN": [], "CA": [], "C": [], "O": []}

    for resname, (smiles, heavy_names) in capped_templates.items():
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.ComputeGasteigerCharges(mol)
        # Heavy atoms 0, 1, 2 are N-acetyl cap (CH3-C=O); last 2 heavy atoms are N-methyl cap (N-C)
        n_heavy = mol.GetNumHeavyAtoms()
        core_indices = list(range(3, n_heavy - 2))
        if len(core_indices) != len(heavy_names):
            continue

        for idx_atom, aname in zip(core_indices, heavy_names):
            atom = mol.GetAtomWithIdx(idx_atom)
            q_heavy = float(atom.GetDoubleProp("_GasteigerCharge"))
            if np.isnan(q_heavy):
                q_heavy = 0.0

            h_neighbors = [nbr for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() == 1]
            if atom.GetAtomicNum() == 6:
                # United-atom: fold nonpolar C-H charges onto carbon
                for h_nbr in h_neighbors:
                    qh = float(h_nbr.GetDoubleProp("_GasteigerCharge"))
                    if not np.isnan(qh):
                        q_heavy += qh
                table[(resname, aname)] = round(q_heavy, 3)
            else:
                table[(resname, aname)] = round(q_heavy, 3)
                h_labels = (
                    polar_h_map.get(("BACKBONE", aname), [])
                    if aname == "N" and resname != "PRO"
                    else polar_h_map.get((resname, aname), [])
                )
                if h_neighbors and h_labels:
                    q_each_h = round(
                        float(np.mean([
                            float(h.GetDoubleProp("_GasteigerCharge"))
                            for h in h_neighbors
                            if not np.isnan(float(h.GetDoubleProp("_GasteigerCharge")))
                        ])),
                        3,
                    )
                    for h_lbl in h_labels:
                        table[(resname, h_lbl)] = q_each_h
                        if h_lbl == "HN":
                            backbone_samples["HN"].append(q_each_h)

            if aname in backbone_samples and resname != "PRO":
                backbone_samples[aname].append(table[(resname, aname)])

    for b_atom, vals in backbone_samples.items():
        if vals:
            table[("BACKBONE", b_atom)] = round(float(np.mean(vals)), 3)
    table[("BACKBONE", "H")] = table.get(("BACKBONE", "HN"), 0.165)
    return table


GASTEIGER_RESIDUE_CHARGES = _build_gasteiger_residue_table()


class _ChainReceptorSelector(Select):
    """Selects specific receptor chains while keeping standard residues and catalytic metals."""

    def __init__(self, allowed_chains: set[str], keep_metals: bool = True):
        self.allowed_chains = allowed_chains
        self.keep_metals = keep_metals

    def accept_chain(self, chain):
        return chain.id in self.allowed_chains

    def accept_residue(self, residue):
        hetflag = residue.id[0]
        resname = residue.get_resname().strip().upper()
        if hetflag == " ":
            return True
        if self.keep_metals and resname in RECEPTOR_METAL_IONS:
            return True
        return False

    def accept_atom(self, atom):
        return atom.get_altloc() in (" ", "A", "1")


class _SingleLigandSelector(Select):
    """Isolates a single co-crystallized ligand instance by chain, residue number, and name."""

    def __init__(self, chain_id: str, resseq: int, icode: str, resname: str):
        self.chain_id = chain_id
        self.resseq = resseq
        self.icode = icode
        self.resname = resname.upper()

    def accept_chain(self, chain):
        return chain.id == self.chain_id

    def accept_residue(self, residue):
        return (
            residue.id[0].startswith("H_")
            and residue.id[1] == self.resseq
            and residue.id[2] == self.icode
            and residue.get_resname().strip().upper() == self.resname
        )


def _download_file(url: str, destination: Path) -> bool:
    """Download a file from RCSB if not already cached locally."""
    if destination.exists() and destination.stat().st_size > 100:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "vina-docking-validator/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            destination.write_bytes(resp.read())
        return True
    except Exception:
        return False


def _unit_vec(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=float)


def _build_polar_hydrogens_for_residue(res, prev_c_coord: np.ndarray | None) -> list[tuple[str, np.ndarray]]:
    """
    Construct ideal 3D coordinates for polar hydrogens (HD) on backbone amides
    and polar/charged side chains without external CLI dependencies.
    """
    resname = res.get_resname().strip().upper()
    polar_hs: list[tuple[str, np.ndarray]] = []

    def get_xyz(aname: str) -> np.ndarray | None:
        return np.array(res[aname].get_coord(), dtype=float) if aname in res else None

    # 1. Backbone amide HN
    n_xyz = get_xyz("N")
    ca_xyz = get_xyz("CA")
    if resname != "PRO" and n_xyz is not None and ca_xyz is not None and prev_c_coord is not None:
        bisector = _unit_vec(_unit_vec(n_xyz - prev_c_coord) + _unit_vec(n_xyz - ca_xyz))
        polar_hs.append(("HN", n_xyz + 1.01 * bisector))

    # 2. Side-chain polar hydrogens
    if resname == "SER":
        og, cb, ca = get_xyz("OG"), get_xyz("CB"), get_xyz("CA")
        if og is not None and cb is not None:
            ref_dir = _unit_vec(cb - ca) if ca is not None else np.array([0.0, 0.0, 1.0])
            axis = _unit_vec(og - cb)
            perp = _unit_vec(ref_dir - np.dot(ref_dir, axis) * axis)
            h_dir = _unit_vec(np.cos(np.deg2rad(70.5)) * axis + np.sin(np.deg2rad(70.5)) * perp)
            polar_hs.append(("HG", og + 0.96 * h_dir))

    elif resname == "THR":
        og1, cb, ca = get_xyz("OG1"), get_xyz("CB"), get_xyz("CA")
        if og1 is not None and cb is not None:
            ref_dir = _unit_vec(cb - ca) if ca is not None else np.array([0.0, 0.0, 1.0])
            axis = _unit_vec(og1 - cb)
            perp = _unit_vec(ref_dir - np.dot(ref_dir, axis) * axis)
            h_dir = _unit_vec(np.cos(np.deg2rad(70.5)) * axis + np.sin(np.deg2rad(70.5)) * perp)
            polar_hs.append(("HG1", og1 + 0.96 * h_dir))

    elif resname == "TYR":
        oh, cz, ce1 = get_xyz("OH"), get_xyz("CZ"), get_xyz("CE1")
        if oh is not None and cz is not None:
            axis = _unit_vec(oh - cz)
            ref_dir = _unit_vec(ce1 - cz) if ce1 is not None else np.array([0.0, 1.0, 0.0])
            perp = _unit_vec(ref_dir - np.dot(ref_dir, axis) * axis)
            h_dir = _unit_vec(np.cos(np.deg2rad(70.5)) * axis + np.sin(np.deg2rad(70.5)) * perp)
            polar_hs.append(("HH", oh + 0.96 * h_dir))

    elif resname == "CYS":
        sg, cb, ca = get_xyz("SG"), get_xyz("CB"), get_xyz("CA")
        if sg is not None and cb is not None:
            ref_dir = _unit_vec(cb - ca) if ca is not None else np.array([0.0, 0.0, 1.0])
            axis = _unit_vec(sg - cb)
            perp = _unit_vec(ref_dir - np.dot(ref_dir, axis) * axis)
            h_dir = _unit_vec(np.cos(np.deg2rad(84.0)) * axis + np.sin(np.deg2rad(84.0)) * perp)
            polar_hs.append(("HG", sg + 1.34 * h_dir))

    elif resname == "TRP":
        ne1, cd1, ce2 = get_xyz("NE1"), get_xyz("CD1"), get_xyz("CE2")
        if ne1 is not None and cd1 is not None and ce2 is not None:
            bisector = _unit_vec(_unit_vec(ne1 - cd1) + _unit_vec(ne1 - ce2))
            polar_hs.append(("HE1", ne1 + 1.01 * bisector))

    elif resname == "HIS":
        nd1, cg, ce1, ne2, cd2 = get_xyz("ND1"), get_xyz("CG"), get_xyz("CE1"), get_xyz("NE2"), get_xyz("CD2")
        if nd1 is not None and cg is not None and ce1 is not None:
            b1 = _unit_vec(_unit_vec(nd1 - cg) + _unit_vec(nd1 - ce1))
            polar_hs.append(("HD1", nd1 + 1.01 * b1))
        if ne2 is not None and cd2 is not None and ce1 is not None:
            b2 = _unit_vec(_unit_vec(ne2 - cd2) + _unit_vec(ne2 - ce1))
            polar_hs.append(("HE2", ne2 + 1.01 * b2))

    elif resname == "ASN":
        nd2, cg, od1 = get_xyz("ND2"), get_xyz("CG"), get_xyz("OD1")
        if nd2 is not None and cg is not None:
            axis = _unit_vec(nd2 - cg)
            ref = _unit_vec(od1 - cg) if od1 is not None else np.array([1.0, 0.0, 0.0])
            perp = _unit_vec(ref - np.dot(ref, axis) * axis)
            polar_hs.append(("HD21", nd2 + 1.01 * _unit_vec(0.5 * axis + 0.866 * perp)))
            polar_hs.append(("HD22", nd2 + 1.01 * _unit_vec(0.5 * axis - 0.866 * perp)))

    elif resname == "GLN":
        ne2, cd, oe1 = get_xyz("NE2"), get_xyz("CD"), get_xyz("OE1")
        if ne2 is not None and cd is not None:
            axis = _unit_vec(ne2 - cd)
            ref = _unit_vec(oe1 - cd) if oe1 is not None else np.array([1.0, 0.0, 0.0])
            perp = _unit_vec(ref - np.dot(ref, axis) * axis)
            polar_hs.append(("HE21", ne2 + 1.01 * _unit_vec(0.5 * axis + 0.866 * perp)))
            polar_hs.append(("HE22", ne2 + 1.01 * _unit_vec(0.5 * axis - 0.866 * perp)))

    elif resname == "LYS":
        nz, ce, cd = get_xyz("NZ"), get_xyz("CE"), get_xyz("CD")
        if nz is not None and ce is not None:
            axis = _unit_vec(nz - ce)
            ref = _unit_vec(cd - ce) if cd is not None else np.array([1.0, 0.0, 0.0])
            u = _unit_vec(ref - np.dot(ref, axis) * axis)
            w = np.cross(axis, u)
            cos_t, sin_t = np.cos(np.deg2rad(70.5)), np.sin(np.deg2rad(70.5))
            for k, ang in enumerate([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0], start=1):
                h_dir = _unit_vec(cos_t * axis + sin_t * (np.cos(ang) * u + np.sin(ang) * w))
                polar_hs.append((f"HZ{k}", nz + 1.01 * h_dir))

    elif resname == "ARG":
        ne, cd, cz = get_xyz("NE"), get_xyz("CD"), get_xyz("CZ")
        nh1, nh2 = get_xyz("NH1"), get_xyz("NH2")
        if ne is not None and cd is not None and cz is not None:
            b_ne = _unit_vec(_unit_vec(ne - cd) + _unit_vec(ne - cz))
            polar_hs.append(("HE", ne + 1.01 * b_ne))
        if cz is not None and ne is not None:
            for nh_name, nh_xyz, lbls in [("NH1", nh1, ("HH11", "HH12")), ("NH2", nh2, ("HH21", "HH22"))]:
                if nh_xyz is not None:
                    axis = _unit_vec(nh_xyz - cz)
                    ref = _unit_vec(ne - cz)
                    perp = _unit_vec(ref - np.dot(ref, axis) * axis)
                    polar_hs.append((lbls[0], nh_xyz + 1.01 * _unit_vec(0.5 * axis + 0.866 * perp)))
                    polar_hs.append((lbls[1], nh_xyz + 1.01 * _unit_vec(0.5 * axis - 0.866 * perp)))

    return polar_hs


def _autodock_atom_type(element: str, atom_name: str, resname: str) -> str:
    """Assign AutoDock4 / AutoDock Vina atom type."""
    el = element.strip().upper()
    aname = atom_name.strip().upper()
    if (resname, aname) in AROMATIC_RESIDUE_ATOMS:
        return "A"
    if el == "C":
        return "C"
    if el == "N":
        if resname == "HIS" and aname in {"ND1", "NE2"}:
            return "NA"
        return "N"
    if el == "O":
        return "OA"
    if el == "S":
        return "SA"
    if el == "H":
        return "HD"
    if el in {"ZN", "MG", "CA", "MN", "FE", "CU"}:
        return el.capitalize() if len(el) == 2 else el
    return el or "C"


def _lookup_charge(charge_model: str, resname: str, aname: str) -> float:
    """Retrieve partial charge for a residue atom under 'kollman' or 'gasteiger'."""
    table = KOLLMAN_CHARGES if charge_model == "kollman" else GASTEIGER_RESIDUE_CHARGES
    if (resname, aname) in table:
        return table[(resname, aname)]
    if ("BACKBONE", aname) in table:
        return table[("BACKBONE", aname)]
    return 0.0


def _write_dual_charge_receptor_pdbqts(
    pdb_path: Path,
    kollman_pdbqt_path: Path,
    gasteiger_pdbqt_path: Path,
) -> dict:
    """
    Convert a clean receptor (.pdb) into BOTH Kollman and Gasteiger rigid .pdbqt files
    with identical 3D polar hydrogens (HD) and atom ordering, returning charge audit metrics.
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("rec", str(pdb_path))[0]

    lines_kollman = ["REMARK  Rigid receptor with Kollman partial charges and polar HD atoms\n"]
    lines_gasteiger = ["REMARK  Rigid receptor with Gasteiger partial charges and polar HD atoms\n"]

    serial = 1
    hd_count = 0
    kollman_vals = []
    gasteiger_vals = []

    for chain in structure:
        prev_c_coord = None
        for res in chain:
            resname = res.get_resname().strip().upper()
            resseq = res.id[1]
            icode = res.id[2] if res.id[2] != " " else ""
            record = "HETATM" if res.id[0] != " " else "ATOM  "

            # Emit heavy atoms (skip raw PDB hydrogens; polar HDs are built consistently below)
            for atom in res:
                aname = atom.get_name().strip().upper()
                el = (atom.element or aname[0]).strip().upper()
                if el == "H":
                    continue

                x, y, z = atom.get_coord()
                occ = atom.get_occupancy() if atom.get_occupancy() is not None else 1.0
                bfac = atom.get_bfactor() if atom.get_bfactor() is not None else 0.0

                q_k = _lookup_charge("kollman", resname, aname)
                q_g = _lookup_charge("gasteiger", resname, aname)
                kollman_vals.append(q_k)
                gasteiger_vals.append(q_g)

                ad_type = _autodock_atom_type(el, aname, resname)
                aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
                prefix = (
                    f"{record:<6s}{serial:5d} {aname_fmt:4s} {resname:<3s} {chain.id:1s}"
                    f"{resseq:4d}{icode:1s}   {x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bfac:6.2f}    "
                )
                lines_kollman.append(f"{prefix}{q_k:+6.3f} {ad_type:<2s}\n")
                lines_gasteiger.append(f"{prefix}{q_g:+6.3f} {ad_type:<2s}\n")
                serial += 1

            # Emit explicit 3D polar hydrogens (HD) for standard amino acids
            if res.id[0] == " ":
                polar_hs = _build_polar_hydrogens_for_residue(res, prev_c_coord)
                for h_name, h_xyz in polar_hs:
                    q_k = _lookup_charge("kollman", resname, h_name)
                    q_g = _lookup_charge("gasteiger", resname, h_name)
                    kollman_vals.append(q_k)
                    gasteiger_vals.append(q_g)
                    hd_count += 1

                    h_fmt = f" {h_name:<3s}" if len(h_name) < 4 else f"{h_name:<4s}"
                    prefix = (
                        f"ATOM  {serial:5d} {h_fmt:4s} {resname:<3s} {chain.id:1s}"
                        f"{resseq:4d}{icode:1s}   {h_xyz[0]:8.3f}{h_xyz[1]:8.3f}{h_xyz[2]:8.3f}  1.00  0.00    "
                    )
                    lines_kollman.append(f"{prefix}{q_k:+6.3f} HD\n")
                    lines_gasteiger.append(f"{prefix}{q_g:+6.3f} HD\n")
                    serial += 1

                prev_c_coord = np.array(res["C"].get_coord(), dtype=float) if "C" in res else None
            else:
                prev_c_coord = None

        lines_kollman.append("TER\n")
        lines_gasteiger.append("TER\n")

    kollman_pdbqt_path.write_text("".join(lines_kollman), encoding="utf-8")
    gasteiger_pdbqt_path.write_text("".join(lines_gasteiger), encoding="utf-8")

    return {
        "total_atoms": len(kollman_vals),
        "polar_hd_atoms": hd_count,
        "kollman_charge_range": [round(float(min(kollman_vals)), 3), round(float(max(kollman_vals)), 3)],
        "kollman_net_charge": round(float(sum(kollman_vals)), 3),
        "gasteiger_charge_range": [round(float(min(gasteiger_vals)), 3), round(float(max(gasteiger_vals)), 3)],
        "gasteiger_net_charge": round(float(sum(gasteiger_vals)), 3),
    }


def _prepare_ligand_pdbqt(lig_pdb: Path, ideal_sdf: Path | None, lig_pdbqt: Path) -> Chem.Mol:
    """
    Restore native ligand bond orders using RCSB _ideal.sdf template (if available),
    add explicit hydrogens, and write a Gasteiger-charged .pdbqt using Meeko.
    """
    crystal_mol = Chem.MolFromPDBFile(str(lig_pdb), removeHs=True)
    if crystal_mol is None:
        raise ValueError(f"RDKit could not parse ligand coordinates from {lig_pdb}")

    if ideal_sdf and ideal_sdf.exists():
        template_mol = Chem.MolFromMolFile(str(ideal_sdf), removeHs=True)
        if template_mol is not None:
            try:
                crystal_mol = AllChem.AssignBondOrdersFromTemplate(template_mol, crystal_mol)
            except Exception:
                pass

    mol_with_hs = Chem.AddHs(crystal_mol, addCoords=True)
    preparator = MoleculePreparation()
    mol_setups = preparator.prepare(mol_with_hs)
    pdbqt_str, is_ok, err_msg = PDBQTWriterLegacy.write_string(mol_setups[0])
    if not is_ok:
        raise RuntimeError(f"Meeko failed to prepare ligand {lig_pdb.name}: {err_msg}")

    lig_pdbqt.write_text(pdbqt_str, encoding="utf-8")
    return Chem.RemoveHs(crystal_mol)


def prepare_protein(
    pdb_id: str,
    output_dir: str | Path | None = None,
    target_ligand: str | None = None,
    primary_chain: str | None = None,
    targeted_box_padding: float = 12.0,
    targeted_box_min_size: float = 20.0,
    blind_box_padding: float = 10.0,
    keep_metals: bool = True,
    max_chain_combinations: int = 16,
) -> dict:
    """
    Prepare any PDB protein-ligand crystal structure for AutoDock Vina validation.

    Given only a `pdb_id`, downloads the crystal from RCSB PDB and returns:
      - Native co-crystallized ligand (.pdb, _ideal.sdf, Gasteiger .pdbqt) + all crystal copies.
      - Clean protein (.pdb) plus BOTH Kollman (_kollman.pdbqt) and Gasteiger (_gasteiger.pdbqt)
        receptors with explicit 3D polar hydrogens (HD) for:
          * Primary chain alone (e.g., 'chain_A').
          * All combinations of the primary chain with the other chains
            (e.g., 'chains_A_B', 'chains_A_C', 'chains_A_B_C').
      - Center coordinates (X, Y, Z) and box dimensions (size_x, size_y, size_z)
        for both targeted docking (ligand-centered) and blind docking (per chain configuration).
    """
    pdb_code = pdb_id.strip().upper()
    if output_dir is None:
        root = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "scripts" else Path.cwd()
        base_dir = root / "data" / pdb_code
    else:
        base_dir = Path(output_dir).resolve()

    lig_dir = base_dir / "native_ligand"
    rec_dir = base_dir / "receptors"
    lig_dir.mkdir(parents=True, exist_ok=True)
    rec_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download raw PDB structure from RCSB
    raw_pdb = base_dir / f"{pdb_code}_raw.pdb"
    pdb_url = f"https://files.rcsb.org/download/{pdb_code}.pdb"
    if not _download_file(pdb_url, raw_pdb):
        raise ConnectionError(f"Failed to download PDB '{pdb_code}' from {pdb_url}.")

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_code, str(raw_pdb))
    model = structure[0]

    # 2. Detect polypeptide chains and organic ligand candidates
    protein_chains = []
    ligand_candidates = {}

    for chain in model:
        has_aa = False
        for res in chain:
            hetflag = res.id[0]
            resname = res.get_resname().strip().upper()
            if hetflag == " ":
                has_aa = True
            elif hetflag.startswith("H_"):
                if resname in WATERS or resname in CRYSTAL_ADDITIVES or resname in RECEPTOR_METAL_IONS:
                    continue
                heavy_atoms = [a for a in res if a.element != "H"]
                if len(heavy_atoms) < 6:
                    continue
                coords = np.array([a.get_coord() for a in heavy_atoms])
                ligand_candidates.setdefault(resname, []).append({
                    "resname": resname,
                    "chain": chain.id,
                    "resseq": res.id[1],
                    "icode": res.id[2],
                    "heavy_atoms": len(heavy_atoms),
                    "coords": coords,
                    "center": coords.mean(axis=0),
                })
        if has_aa:
            protein_chains.append(chain.id)

    if not protein_chains:
        raise ValueError(f"No polypeptide chains found in {pdb_code}.")
    if not ligand_candidates:
        raise ValueError(
            f"No co-crystallized organic ligand (>=6 heavy atoms) detected in {pdb_code}."
        )

    if target_ligand:
        selected_resname = target_ligand.strip().upper()
        if selected_resname not in ligand_candidates:
            raise ValueError(
                f"Ligand '{selected_resname}' not found in {pdb_code}. Available: {list(ligand_candidates.keys())}"
            )
    else:
        selected_resname = max(
            ligand_candidates.keys(),
            key=lambda k: (ligand_candidates[k][0]["heavy_atoms"], len(ligand_candidates[k]))
        )

    lig_instances = ligand_candidates[selected_resname]
    primary_lig = lig_instances[0]

    # 3. Export native ligand, ideal SDF template, Meeko PDBQT, and crystallographic copies
    io = PDBIO()
    io.set_structure(structure)

    lig_ref_pdb = lig_dir / f"native_ligand_{pdb_code}_{selected_resname}_primary.pdb"
    io.save(
        str(lig_ref_pdb),
        _SingleLigandSelector(
            primary_lig["chain"], primary_lig["resseq"], primary_lig["icode"], selected_resname
        ),
    )

    ideal_sdf = lig_dir / f"{selected_resname}_ideal.sdf"
    has_ideal = _download_file(f"https://files.rcsb.org/ligands/view/{selected_resname}_ideal.sdf", ideal_sdf)

    lig_ref_pdbqt = lig_dir / f"native_ligand_{pdb_code}_{selected_resname}_primary.pdbqt"
    _prepare_ligand_pdbqt(lig_ref_pdb, ideal_sdf if has_ideal else None, lig_ref_pdbqt)

    crystal_copies = []
    for copy_idx, inst in enumerate(lig_instances, start=1):
        copy_tag = f"{selected_resname}_{inst['chain']}_{inst['resseq']}"
        copy_pdb = lig_dir / f"copy_{copy_idx}_{copy_tag}.pdb"
        copy_pdbqt = lig_dir / f"copy_{copy_idx}_{copy_tag}.pdbqt"
        io.save(
            str(copy_pdb),
            _SingleLigandSelector(inst["chain"], inst["resseq"], inst["icode"], selected_resname),
        )
        _prepare_ligand_pdbqt(copy_pdb, ideal_sdf if has_ideal else None, copy_pdbqt)
        crystal_copies.append({
            "id": copy_tag,
            "chain": inst["chain"],
            "resseq": int(inst["resseq"]),
            "pdb": str(copy_pdb),
            "pdbqt": str(copy_pdbqt),
            "center": [round(float(v), 3) for v in inst["center"]],
        })

    # Targeted docking coordinates & box dimensions
    lig_coords = primary_lig["coords"]
    ligand_center = [round(float(v), 3) for v in lig_coords.mean(axis=0)]
    lig_span = lig_coords.max(axis=0) - lig_coords.min(axis=0)
    targeted_box = [
        round(float(v), 1) for v in np.maximum(lig_span + targeted_box_padding, targeted_box_min_size)
    ]

    # 4. Identify primary chain (highest number of atomic contacts <= 4.5 A with native ligand)
    if primary_chain is None:
        best_chain = protein_chains[0]
        max_contacts = -1
        for cid in protein_chains:
            chain_coords = np.array([
                a.get_coord()
                for res in model[cid]
                if res.id[0] == " "
                for a in res
                if a.element != "H"
            ])
            if len(chain_coords) == 0:
                continue
            dists = np.linalg.norm(chain_coords[:, None, :] - lig_coords[None, :, :], axis=-1)
            n_contacts = int((dists <= 4.5).sum())
            if n_contacts > max_contacts:
                max_contacts = n_contacts
                best_chain = cid
        primary_chain = best_chain
    else:
        primary_chain = primary_chain.strip()
        if primary_chain not in protein_chains:
            raise ValueError(
                f"Primary chain '{primary_chain}' not found in {pdb_code}. Available chains: {protein_chains}"
            )

    other_chains = [c for c in protein_chains if c != primary_chain]

    # 5. Build chain configurations: primary chain alone + all combinations with remaining chains
    chain_combinations = [[primary_chain]]
    if other_chains:
        all_combos = []
        for r in range(1, len(other_chains) + 1):
            for sub in itertools.combinations(other_chains, r):
                all_combos.append([primary_chain] + list(sub))

        if len(all_combos) <= max_chain_combinations:
            chain_combinations.extend(all_combos)
        else:
            for sec_c in other_chains:
                chain_combinations.append([primary_chain, sec_c])
            chain_combinations.append([primary_chain] + other_chains)

    protein_configurations = {}
    for combo in chain_combinations:
        chain_label = "+".join(combo)
        config_key = (
            f"chain_{primary_chain}_only"
            if len(combo) == 1
            else f"chains_{'_'.join(combo)}"
        )
        config_type = (
            "primary_chain_only"
            if len(combo) == 1
            else ("full_complex" if len(combo) == len(protein_chains) else "chain_combination")
        )

        rec_pdb = rec_dir / f"receptor_{pdb_code}_{config_key}.pdb"
        rec_kollman_pdbqt = rec_dir / f"receptor_{pdb_code}_{config_key}_kollman.pdbqt"
        rec_gasteiger_pdbqt = rec_dir / f"receptor_{pdb_code}_{config_key}_gasteiger.pdbqt"

        io.save(str(rec_pdb), _ChainReceptorSelector(set(combo), keep_metals=keep_metals))
        charge_audit = _write_dual_charge_receptor_pdbqts(
            rec_pdb, rec_kollman_pdbqt, rec_gasteiger_pdbqt
        )

        # Blind docking center & box dimensions for this chain configuration
        sub_coords = np.array([
            a.get_coord()
            for cid in combo
            for res in model[cid]
            if res.id[0] == " "
            for a in res
            if a.element != "H"
        ])
        protein_center = [round(float(v), 3) for v in sub_coords.mean(axis=0)]
        protein_span = sub_coords.max(axis=0) - sub_coords.min(axis=0)
        blind_box = [round(float(v), 1) for v in (protein_span + blind_box_padding)]

        protein_configurations[config_key] = {
            "label": chain_label,
            "type": config_type,
            "chains": combo,
            "pdb": str(rec_pdb),
            "pdbqt_kollman": str(rec_kollman_pdbqt),
            "pdbqt_gasteiger": str(rec_gasteiger_pdbqt),
            "protein_center": protein_center,
            "blind_box": blind_box,
            "protein_dimensions_A": [round(float(v), 1) for v in protein_span],
            "charge_audit": charge_audit,
        }

    # 6. Consolidate output dictionary and write JSON manifest
    result = {
        "pdb_id": pdb_code,
        "workspace_dir": str(base_dir),
        "all_pdb_chains": protein_chains,
        "primary_chain": primary_chain,
        "other_chains": other_chains,
        "native_ligand": {
            "resname": selected_resname,
            "chain": primary_lig["chain"],
            "resseq": int(primary_lig["resseq"]),
            "heavy_atoms": int(primary_lig["heavy_atoms"]),
            "pdb": str(lig_ref_pdb),
            "pdbqt": str(lig_ref_pdbqt),
            "ideal_sdf": str(ideal_sdf) if has_ideal else None,
            "ligand_center": ligand_center,
            "targeted_box": targeted_box,
            "crystal_copies": crystal_copies,
        },
        "protein_configurations": protein_configurations,
    }

    manifest_path = base_dir / f"prep_manifest_{pdb_code}.json"
    manifest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["manifest_json"] = str(manifest_path)

    print(f"\n[OK] Protein preparation completed for {pdb_code}:")
    print(f"  - Native Ligand   : {selected_resname} (Chain {primary_lig['chain']}) | Center: {ligand_center} | Targeted Box: {targeted_box}")
    print(f"  - Crystal Copies  : {len(crystal_copies)} ({[c['id'] for c in crystal_copies]})")
    print(f"  - Primary Chain   : {primary_chain} | Other Chains: {other_chains}")
    for k, v in protein_configurations.items():
        aud = v["charge_audit"]
        print(
            f"  - Config '{k}' ({v['label']}): Center={v['protein_center']} | Blind Box={v['blind_box']} | "
            f"Polar HD={aud['polar_hd_atoms']} | Kollman net={aud['kollman_net_charge']:+.2f} | "
            f"Gasteiger net={aud['gasteiger_net_charge']:+.2f}"
        )

    return result