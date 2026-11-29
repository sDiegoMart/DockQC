"""
docking_engine.py
-----------------
Automated end-to-end protein docking validation engine for AutoDock Vina.
Given only a `pdb_id`, executes:
  1. Multi-chain & dual-charge structure preparation (Kollman vs. Gasteiger).
  2. Chain-combination and charge-model comparative benchmark (targeted & blind).
  3. Exhaustiveness calibration sweeps (up to 24 for targeted; up to 128 for blind).
  4. Multi-seed stochastic reproducibility replicates with OS-entropy random seeds.
  5. In-place multi-paradigm rescoring (AD4.2 Physics, Vinardo, ML RF/XGB, PyTorch DL).
  6. Optimal parameter recommendation and structured JSON/CSV report export.
"""

import re
import json
import time
import secrets
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, NeighborSearch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from meeko import PDBQTMolecule, RDKitMolCreate

from .conf import setup_environment
from .prep_receptor import prepare_protein
from .rescoring import MultiParadigmRescorer

RDLogger.DisableLog("rdApp.*")


def compute_in_situ_rmsd(
    ref_mol: Chem.Mol,
    ref_coords: np.ndarray,
    probe_mol: Chem.Mol,
) -> float:
    """
    Compute symmetry-aware heavy-atom RMSD in situ (without translating or rotating
    docked coordinates) using neutral molecular graph isomorphism.
    """
    probe_coords = probe_mol.GetConformer().GetPositions()
    if len(ref_coords) != len(probe_coords) or len(ref_coords) == 0:
        return float("nan")

    def _neutral_graph(mol: Chem.Mol) -> Chem.Mol:
        rw = Chem.RWMol(Chem.RemoveHs(mol))
        for atom in rw.GetAtoms():
            atom.SetFormalCharge(0)
            atom.SetNumRadicalElectrons(0)
        for bond in rw.GetBonds():
            bond.SetBondType(Chem.BondType.SINGLE)
            bond.SetIsAromatic(False)
        Chem.SanitizeMol(rw)
        return rw

    try:
        matches = _neutral_graph(ref_mol).GetSubstructMatches(
            _neutral_graph(probe_mol), uniquify=False
        )
    except Exception:
        matches = []

    if not matches:
        matches = [tuple(range(len(ref_coords)))]

    best_rmsd = float("inf")
    for match in matches:
        diff = ref_coords[list(match)] - probe_coords
        rmsd = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
        if rmsd < best_rmsd:
            best_rmsd = rmsd
    return best_rmsd


def _extract_contact_residues(
    neighbor_search: NeighborSearch,
    coords: np.ndarray,
    radius: float = 4.0,
) -> set[tuple[str, int, str]]:
    """Return the set of (chain_id, resseq, resname) within `radius` Angstroms."""
    residues = set()
    for pt in coords:
        for atom in neighbor_search.search(pt, radius, level="A"):
            res = atom.get_parent()
            residues.add((res.get_parent().id, int(res.id[1]), res.get_resname().strip()))
    return residues


def _resolve_vina_binary(workspace_root: Path) -> str:
    """Locate configured AutoDock Vina binary or trigger environment setup."""
    env_json = workspace_root / "data" / "env_config.json"
    if env_json.exists():
        cfg = json.loads(env_json.read_text(encoding="utf-8"))
        vina_bin = cfg.get("versions", {}).get("vina_bin", "")
        if vina_bin and Path(vina_bin).exists():
            return vina_bin

    cfg = setup_environment(project_root=workspace_root, install_dl=True)
    return cfg["versions"]["vina_bin"]


def _run_single_vina_docking(
    vina_bin: str,
    receptor_pdbqt: str | Path,
    ligand_pdbqt: str | Path,
    center: list[float],
    box_size: list[float],
    exhaustiveness: int,
    seed: int,
    out_pdbqt: Path,
    num_modes: int = 20,
    energy_range: float = 100.0,
    scoring: str = "vina",
) -> tuple[float, int]:
    """Execute AutoDock Vina CLI and return (elapsed_seconds, confirmed_seed)."""
    cmd = [
        str(vina_bin),
        "--receptor", str(receptor_pdbqt),
        "--ligand", str(ligand_pdbqt),
        "--center_x", f"{center[0]:.3f}",
        "--center_y", f"{center[1]:.3f}",
        "--center_z", f"{center[2]:.3f}",
        "--size_x", f"{box_size[0]:.1f}",
        "--size_y", f"{box_size[1]:.1f}",
        "--size_z", f"{box_size[2]:.1f}",
        "--scoring", scoring,
        "--exhaustiveness", str(exhaustiveness),
        "--seed", str(seed),
        "--num_modes", str(num_modes),
        "--energy_range", str(energy_range),
        "--out", str(out_pdbqt),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed_s = round(time.perf_counter() - t0, 3)

    if proc.returncode != 0 or not out_pdbqt.exists():
        raise RuntimeError(
            f"AutoDock Vina execution failed (exit={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        )

    m_seed = re.search(r"random seed:\s*(-?\d+)", proc.stdout, re.IGNORECASE)
    confirmed_seed = int(m_seed.group(1)) if m_seed else int(seed)
    return elapsed_s, confirmed_seed


def _evaluate_docked_poses(
    out_pdbqt: Path,
    out_sdf: Path,
    receptor_pdbqt: str | Path,
    rescorer: MultiParadigmRescorer,
    protocol: str,
    primary_ref: dict,
    crystal_copies: list[dict],
    neighbor_search: NeighborSearch,
    run_vinardo: bool = True,
) -> pd.DataFrame:
    """
    Convert docked PDBQT modes to RDKit conformers, compute in-situ RMSD, COM distance,
    and native contact recovery (Fnat), perform multi-paradigm rescoring (AD4.2, Vinardo,
    ML, DL, Consensus), and export an annotated multi-conformer SDF.
    """
    df_scores = rescorer.rescore_pdbqt_poses(
        receptor_pdbqt=receptor_pdbqt,
        poses_pdbqt=out_pdbqt,
        run_vinardo=run_vinardo,
    )
    if df_scores.empty:
        return df_scores

    pmol = PDBQTMolecule.from_file(str(out_pdbqt), skip_typing=True)
    rdmol_conformers = RDKitMolCreate.from_pdbqt_mol(pmol)[0]
    n_confs = rdmol_conformers.GetNumConformers()

    writer = Chem.SDWriter(str(out_sdf))
    geom_rows = []

    for idx in range(min(n_confs, len(df_scores))):
        raw_pose = Chem.RemoveHs(Chem.Mol(rdmol_conformers, False, idx))
        try:
            assigned_pose = AllChem.AssignBondOrdersFromTemplate(primary_ref["mol"], raw_pose)
        except Exception:
            assigned_pose = raw_pose

        pose_coords = assigned_pose.GetConformer().GetPositions()
        pose_com = pose_coords.mean(axis=0)
        pose_contacts = _extract_contact_residues(neighbor_search, pose_coords, radius=4.0)

        if protocol == "targeted":
            rmsd_val = compute_in_situ_rmsd(primary_ref["mol"], primary_ref["coords"], assigned_pose)
            dcom_val = float(np.linalg.norm(pose_com - primary_ref["com"]))
            native_set = primary_ref["native_contacts"]
            fnat_val = len(pose_contacts & native_set) / max(len(native_set), 1)
            matched_site = primary_ref["id"]
        else:
            # Evaluate against all crystallographic copies to avoid symmetric site false negatives
            best_match = None
            for copy_ref in crystal_copies:
                d_c = float(np.linalg.norm(pose_com - copy_ref["com"]))
                r_c = compute_in_situ_rmsd(copy_ref["mol"], copy_ref["coords"], assigned_pose)
                nat_c = copy_ref["native_contacts"]
                f_c = len(pose_contacts & nat_c) / max(len(nat_c), 1)
                if best_match is None or r_c < best_match["rmsd"]:
                    best_match = {
                        "rmsd": r_c,
                        "dcom": d_c,
                        "fnat": f_c,
                        "site": copy_ref["id"],
                    }
            rmsd_val = best_match["rmsd"]
            dcom_val = best_match["dcom"]
            fnat_val = best_match["fnat"]
            matched_site = best_match["site"]

        row_sc = df_scores.iloc[idx]
        assigned_pose.SetProp("_Name", f"{protocol}_mode_{idx + 1}")
        assigned_pose.SetProp("Vina_kcal", f"{row_sc['vina_kcal']:.3f}")
        assigned_pose.SetProp("AD4_Total_kcal", f"{row_sc['ad4_total_kcal']:.3f}")
        assigned_pose.SetProp("ML_XGB_pKd", f"{row_sc['ml_xgb_pkd']:.3f}")
        assigned_pose.SetProp("DL_Affinity_pKd", f"{row_sc['dl_affinity_pkd']:.3f}")
        assigned_pose.SetProp("DL_Pose_Confidence", f"{row_sc['dl_pose_confidence']:.4f}")
        assigned_pose.SetProp("Consensus_ZScore", f"{row_sc['consensus_zscore']:.3f}")
        assigned_pose.SetProp("Consensus_Rank", str(int(row_sc["consensus_rank"])))
        assigned_pose.SetProp("RMSD_in_situ_A", f"{rmsd_val:.3f}")
        assigned_pose.SetProp("Dist_COM_A", f"{dcom_val:.3f}")
        assigned_pose.SetProp("Matched_Site", matched_site)
        writer.write(assigned_pose)

        geom_rows.append({
            "matched_site": matched_site,
            "rmsd_A": round(float(rmsd_val), 3),
            "dist_com_A": round(float(dcom_val), 3),
            "fnat_pct": round(float(fnat_val * 100.0), 1),
        })

    writer.close()
    df_geom = pd.DataFrame(geom_rows)
    return pd.concat([df_scores.iloc[:len(df_geom)].reset_index(drop=True), df_geom], axis=1)


def validate_protein(
    pdb_id: str,
    workspace_root: str | Path | None = None,
    target_ligand: str | None = None,
    primary_chain: str | None = None,
    targeted_exhaustiveness_grid: list[int] | None = None,
    blind_exhaustiveness_grid: list[int] | None = None,
    n_replicates: int = 5,
    rmsd_threshold: float = 2.0,
    blind_com_threshold: float = 5.0,
    run_vinardo_rescore: bool = True,
    seed: int = 42,
) -> dict:
    """
    Main library entry point for complete automated protein validation.

    Given only `pdb_id`, performs:
      1. Structure download, cleaning, native ligand extraction, chain combinations
         (primary chain alone + combinations with remaining chains), and dual-charge
         receptor generation (Kollman vs. Gasteiger).
      2. Comparative benchmark of Chain Configurations x Charge Models (Kollman vs. Gasteiger)
         for both Targeted and Blind docking.
      3. Exhaustiveness calibration sweeps (up to 24 for Targeted; up to 128 for Blind).
      4. Multi-seed random reproducibility runs (N replicates) with full ML/DL/Physics rescoring.
      5. Saves all CSVs, PDB/SDF best poses, and JSON summary manifest.

    Returns
    -------
    dict
        Comprehensive validation dictionary ready for programmatic inspection or
        direct passing to `generate_validation_figures(validation_result)`.
    """
    pdb_code = pdb_id.strip().upper()
    if workspace_root is None:
        root = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "scripts" else Path.cwd()
    else:
        root = Path(workspace_root).resolve()

    vina_bin = _resolve_vina_binary(root)
    rescorer = MultiParadigmRescorer(vina_bin=vina_bin, seed=seed)

    if targeted_exhaustiveness_grid is None:
        targeted_exhaustiveness_grid = [8, 12, 16, 20, 24]
    else:
        targeted_exhaustiveness_grid = sorted([int(e) for e in targeted_exhaustiveness_grid if int(e) <= 24])

    if blind_exhaustiveness_grid is None:
        blind_exhaustiveness_grid = [8, 16, 24, 32, 64, 96, 128]
    else:
        blind_exhaustiveness_grid = sorted([int(e) for e in blind_exhaustiveness_grid if int(e) <= 128])

    print("=" * 80)
    print(f"AUTOMATED DOCKING VALIDATION PIPELINE | PDB: {pdb_code}")
    print("=" * 80)

    # --------------------------------------------------------------------------
    # STEP 1: Structural Preparation (Chain Combos + Kollman & Gasteiger)
    # --------------------------------------------------------------------------
    prep = prepare_protein(
        pdb_id=pdb_code,
        output_dir=root / "data" / pdb_code,
        target_ligand=target_ligand,
        primary_chain=primary_chain,
    )
    val_dir = Path(prep["workspace_dir"]) / "validation"
    bench_dir = val_dir / "chain_charge_benchmark"
    sweep_dir = val_dir / "exhaustiveness_sweep"
    repro_dir = val_dir / "reproducibility"
    poses_dir = val_dir / "best_poses"
    for d in [val_dir, bench_dir, sweep_dir, repro_dir, poses_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Load RDKit reference molecules for primary ligand and all crystal copies
    lig_info = prep["native_ligand"]
    ideal_sdf = Path(lig_info["ideal_sdf"]) if lig_info.get("ideal_sdf") else None
    template_mol = Chem.MolFromMolFile(str(ideal_sdf), removeHs=True) if (ideal_sdf and ideal_sdf.exists()) else None

    def _load_clean_ref_mol(pdb_file: str) -> Chem.Mol:
        m = Chem.MolFromPDBFile(pdb_file, removeHs=True)
        if template_mol is not None and m is not None:
            try:
                m = AllChem.AssignBondOrdersFromTemplate(template_mol, m)
            except Exception:
                pass
        return Chem.RemoveHs(m)

    # Spatial neighbor search on full complex for native contact recovery (Fnat)
    full_cfg_key = max(
        prep["protein_configurations"].keys(),
        key=lambda k: len(prep["protein_configurations"][k]["chains"]),
    )
    full_rec_pdb = prep["protein_configurations"][full_cfg_key]["pdb"]
    est_full = PDBParser(QUIET=True).get_structure("full", full_rec_pdb)[0]
    heavy_rec_atoms = [a for a in est_full.get_atoms() if a.get_parent().id[0] == " " and a.element != "H"]
    neighbor_search = NeighborSearch(heavy_rec_atoms)

    crystal_copies_ref = []
    for c_item in lig_info["crystal_copies"]:
        m_c = _load_clean_ref_mol(c_item["pdb"])
        c_xyz = m_c.GetConformer().GetPositions()
        crystal_copies_ref.append({
            "id": c_item["id"],
            "chain": c_item["chain"],
            "pdb": c_item["pdb"],
            "mol": m_c,
            "coords": c_xyz,
            "com": c_xyz.mean(axis=0),
            "native_contacts": _extract_contact_residues(neighbor_search, c_xyz, radius=4.0),
        })

    primary_ref = crystal_copies_ref[0]
    Chem.MolToPDBFile(primary_ref["mol"], str(poses_dir / f"{pdb_code}_crystal_reference.pdb"))

    # --------------------------------------------------------------------------
    # STEP 2: Chain Combination x Charge Model Benchmark (Kollman vs. Gasteiger)
    # --------------------------------------------------------------------------
    print("\n[1/3] Running Chain-Combination x Charge-Model Benchmark (Kollman vs. Gasteiger)...")
    benchmark_rows = []
    bench_pose_tables = {}

    for cfg_key, cfg_data in prep["protein_configurations"].items():
        for charge_model in ["kollman", "gasteiger"]:
            rec_qt = cfg_data[f"pdbqt_{charge_model}"]

            # A) Targeted docking benchmark (Exh = 16)
            tag_t = f"targeted_{cfg_key}_{charge_model}"
            out_qt_t = bench_dir / f"{tag_t}.pdbqt"
            out_sdf_t = bench_dir / f"{tag_t}.sdf"
            t_el, _ = _run_single_vina_docking(
                vina_bin=vina_bin,
                receptor_pdbqt=rec_qt,
                ligand_pdbqt=lig_info["pdbqt"],
                center=lig_info["ligand_center"],
                box_size=lig_info["targeted_box"],
                exhaustiveness=16,
                seed=seed,
                out_pdbqt=out_qt_t,
            )
            df_t = _evaluate_docked_poses(
                out_pdbqt=out_qt_t,
                out_sdf=out_sdf_t,
                receptor_pdbqt=rec_qt,
                rescorer=rescorer,
                protocol="targeted",
                primary_ref=primary_ref,
                crystal_copies=crystal_copies_ref,
                neighbor_search=neighbor_search,
                run_vinardo=run_vinardo_rescore,
            )
            bench_pose_tables[tag_t] = df_t

            m1_t = df_t.iloc[0]
            cons1_t = df_t.sort_values("consensus_rank").iloc[0]
            min_rmsd_t = float(df_t["rmsd_A"].min())
            benchmark_rows.append({
                "protocol": "targeted",
                "chain_config": cfg_key,
                "chains_label": cfg_data["label"],
                "charge_model": charge_model,
                "vina_mode1_kcal": float(m1_t["vina_kcal"]),
                "vina_mode1_rmsd_A": float(m1_t["rmsd_A"]),
                "consensus_top1_mode": int(cons1_t["mode"]),
                "consensus_top1_rmsd_A": float(cons1_t["rmsd_A"]),
                "min_pocket_rmsd_A": round(min_rmsd_t, 3),
                "ad4_elec_top1_kcal": float(cons1_t["ad4_elec_kcal"]),
                "dl_confidence_top1": float(cons1_t["dl_pose_confidence"]),
                "fnat_top1_pct": float(cons1_t["fnat_pct"]),
                "runtime_s": t_el,
                "validated": bool(min(m1_t["rmsd_A"], cons1_t["rmsd_A"]) <= rmsd_threshold),
            })

            # B) Blind docking benchmark (Exh = 24)
            tag_b = f"blind_{cfg_key}_{charge_model}"
            out_qt_b = bench_dir / f"{tag_b}.pdbqt"
            out_sdf_b = bench_dir / f"{tag_b}.sdf"
            b_el, _ = _run_single_vina_docking(
                vina_bin=vina_bin,
                receptor_pdbqt=rec_qt,
                ligand_pdbqt=lig_info["pdbqt"],
                center=cfg_data["protein_center"],
                box_size=cfg_data["blind_box"],
                exhaustiveness=24,
                seed=seed,
                out_pdbqt=out_qt_b,
            )
            df_b = _evaluate_docked_poses(
                out_pdbqt=out_qt_b,
                out_sdf=out_sdf_b,
                receptor_pdbqt=rec_qt,
                rescorer=rescorer,
                protocol="blind",
                primary_ref=primary_ref,
                crystal_copies=crystal_copies_ref,
                neighbor_search=neighbor_search,
                run_vinardo=run_vinardo_rescore,
            )
            bench_pose_tables[tag_b] = df_b

            m1_b = df_b.iloc[0]
            cons1_b = df_b.sort_values("consensus_rank").iloc[0]
            best_geom_b = df_b.sort_values(["rmsd_A", "dist_com_A"]).iloc[0]
            benchmark_rows.append({
                "protocol": "blind",
                "chain_config": cfg_key,
                "chains_label": cfg_data["label"],
                "charge_model": charge_model,
                "vina_mode1_kcal": float(m1_b["vina_kcal"]),
                "vina_mode1_rmsd_A": float(m1_b["rmsd_A"]),
                "consensus_top1_mode": int(cons1_b["mode"]),
                "consensus_top1_rmsd_A": float(cons1_b["rmsd_A"]),
                "min_pocket_rmsd_A": float(best_geom_b["rmsd_A"]),
                "min_dist_com_A": float(best_geom_b["dist_com_A"]),
                "matched_site": str(best_geom_b["matched_site"]),
                "ad4_elec_top1_kcal": float(cons1_b["ad4_elec_kcal"]),
                "dl_confidence_top1": float(cons1_b["dl_pose_confidence"]),
                "fnat_top1_pct": float(cons1_b["fnat_pct"]),
                "runtime_s": b_el,
                "validated": bool(
                    best_geom_b["rmsd_A"] <= rmsd_threshold
                    or best_geom_b["dist_com_A"] <= blind_com_threshold
                ),
            })

    df_benchmark = pd.DataFrame(benchmark_rows)
    df_benchmark.to_csv(val_dir / f"{pdb_code}_chain_charge_benchmark.csv", index=False)

    # Select best (chain_config, charge_model) independently for Targeted and Blind
    sub_bench_t = df_benchmark[df_benchmark["protocol"] == "targeted"].sort_values(
        by=["consensus_top1_rmsd_A", "vina_mode1_rmsd_A", "vina_mode1_kcal"]
    )
    best_t_row = sub_bench_t.iloc[0]
    best_t_cfg = str(best_t_row["chain_config"])
    best_t_charge = str(best_t_row["charge_model"])

    sub_bench_b = df_benchmark[df_benchmark["protocol"] == "blind"].sort_values(
        by=["min_pocket_rmsd_A", "min_dist_com_A", "vina_mode1_kcal"]
    )
    best_b_row = sub_bench_b.iloc[0]
    best_b_cfg = str(best_b_row["chain_config"])
    best_b_charge = str(best_b_row["charge_model"])

    print(f"  -> Best Targeted Setup : {best_t_cfg} | {best_t_charge.upper()} (Consensus Top1 RMSD = {best_t_row['consensus_top1_rmsd_A']:.3f} A)")
    print(f"  -> Best Blind Setup    : {best_b_cfg} | {best_b_charge.upper()} (Min Pocket RMSD = {best_b_row['min_pocket_rmsd_A']:.3f} A)")

    # --------------------------------------------------------------------------
    # STEP 3: Exhaustiveness Calibration Sweeps (Targeted <= 24, Blind <= 128)
    # --------------------------------------------------------------------------
    print("\n[2/3] Running Exhaustiveness Calibration Sweeps (Targeted <= 24, Blind <= 128)...")
    rec_t_opt = prep["protein_configurations"][best_t_cfg][f"pdbqt_{best_t_charge}"]
    rec_b_opt = prep["protein_configurations"][best_b_cfg][f"pdbqt_{best_b_charge}"]
    blind_center_opt = prep["protein_configurations"][best_b_cfg]["protein_center"]
    blind_box_opt = prep["protein_configurations"][best_b_cfg]["blind_box"]

    sweep_targeted_rows = []
    all_targeted_sweep_poses = []
    for exh in targeted_exhaustiveness_grid:
        out_qt = sweep_dir / f"sweep_targeted_exh{exh}.pdbqt"
        out_sdf = sweep_dir / f"sweep_targeted_exh{exh}.sdf"
        el_s, _ = _run_single_vina_docking(
            vina_bin=vina_bin,
            receptor_pdbqt=rec_t_opt,
            ligand_pdbqt=lig_info["pdbqt"],
            center=lig_info["ligand_center"],
            box_size=lig_info["targeted_box"],
            exhaustiveness=exh,
            seed=seed,
            out_pdbqt=out_qt,
        )
        df_modes = _evaluate_docked_poses(
            out_pdbqt=out_qt,
            out_sdf=out_sdf,
            receptor_pdbqt=rec_t_opt,
            rescorer=rescorer,
            protocol="targeted",
            primary_ref=primary_ref,
            crystal_copies=crystal_copies_ref,
            neighbor_search=neighbor_search,
            run_vinardo=run_vinardo_rescore,
        )
        df_modes["exhaustiveness"] = exh
        all_targeted_sweep_poses.append(df_modes)

        m1 = df_modes.iloc[0]
        c1 = df_modes.sort_values("consensus_rank").iloc[0]
        valid_sub = df_modes[df_modes["rmsd_A"] <= rmsd_threshold]
        best_valid = valid_sub.sort_values("vina_kcal").iloc[0] if not valid_sub.empty else df_modes.sort_values("rmsd_A").iloc[0]

        sweep_targeted_rows.append({
            "exhaustiveness": exh,
            "runtime_s": el_s,
            "vina_mode1_kcal": float(m1["vina_kcal"]),
            "vina_mode1_rmsd_A": float(m1["rmsd_A"]),
            "consensus_top1_mode": int(c1["mode"]),
            "consensus_top1_rmsd_A": float(c1["rmsd_A"]),
            "best_pocket_mode": int(best_valid["mode"]),
            "best_pocket_kcal": float(best_valid["vina_kcal"]),
            "best_pocket_rmsd_A": float(best_valid["rmsd_A"]),
            "valid_modes_count": int(len(valid_sub)),
        })

    df_sweep_targeted = pd.DataFrame(sweep_targeted_rows)
    df_sweep_targeted_modes = pd.concat(all_targeted_sweep_poses, ignore_index=True)
    df_sweep_targeted.to_csv(val_dir / f"{pdb_code}_sweep_targeted.csv", index=False)
    df_sweep_targeted_modes.to_csv(val_dir / f"{pdb_code}_sweep_targeted_all_modes.csv", index=False)

    # Pick minimum exhaustiveness achieving <= rmsd_threshold
    ok_t = df_sweep_targeted[
        (df_sweep_targeted["consensus_top1_rmsd_A"] <= rmsd_threshold)
        | (df_sweep_targeted["best_pocket_rmsd_A"] <= rmsd_threshold)
    ]
    optimal_exh_targeted = int(ok_t.iloc[0]["exhaustiveness"]) if not ok_t.empty else int(targeted_exhaustiveness_grid[-1])

    sweep_blind_rows = []
    all_blind_sweep_poses = []
    for exh in blind_exhaustiveness_grid:
        out_qt = sweep_dir / f"sweep_blind_exh{exh}.pdbqt"
        out_sdf = sweep_dir / f"sweep_blind_exh{exh}.sdf"
        el_s, _ = _run_single_vina_docking(
            vina_bin=vina_bin,
            receptor_pdbqt=rec_b_opt,
            ligand_pdbqt=lig_info["pdbqt"],
            center=blind_center_opt,
            box_size=blind_box_opt,
            exhaustiveness=exh,
            seed=seed,
            out_pdbqt=out_qt,
        )
        df_modes = _evaluate_docked_poses(
            out_pdbqt=out_qt,
            out_sdf=out_sdf,
            receptor_pdbqt=rec_b_opt,
            rescorer=rescorer,
            protocol="blind",
            primary_ref=primary_ref,
            crystal_copies=crystal_copies_ref,
            neighbor_search=neighbor_search,
            run_vinardo=run_vinardo_rescore,
        )
        df_modes["exhaustiveness"] = exh
        all_blind_sweep_poses.append(df_modes)

        m1 = df_modes.iloc[0]
        c1 = df_modes.sort_values("consensus_rank").iloc[0]
        best_g = df_modes.sort_values(["rmsd_A", "dist_com_A"]).iloc[0]

        sweep_blind_rows.append({
            "exhaustiveness": exh,
            "runtime_s": el_s,
            "vina_mode1_kcal": float(m1["vina_kcal"]),
            "vina_mode1_rmsd_A": float(m1["rmsd_A"]),
            "vina_mode1_dcom_A": float(m1["dist_com_A"]),
            "consensus_top1_mode": int(c1["mode"]),
            "consensus_top1_rmsd_A": float(c1["rmsd_A"]),
            "best_pocket_mode": int(best_g["mode"]),
            "best_pocket_kcal": float(best_g["vina_kcal"]),
            "best_pocket_rmsd_A": float(best_g["rmsd_A"]),
            "best_pocket_dcom_A": float(best_g["dist_com_A"]),
            "matched_site": str(best_g["matched_site"]),
        })

    df_sweep_blind = pd.DataFrame(sweep_blind_rows)
    df_sweep_blind_modes = pd.concat(all_blind_sweep_poses, ignore_index=True)
    df_sweep_blind.to_csv(val_dir / f"{pdb_code}_sweep_blind.csv", index=False)
    df_sweep_blind_modes.to_csv(val_dir / f"{pdb_code}_sweep_blind_all_modes.csv", index=False)

    ok_b = df_sweep_blind[
        (df_sweep_blind["best_pocket_rmsd_A"] <= rmsd_threshold)
        | (df_sweep_blind["best_pocket_dcom_A"] <= blind_com_threshold)
    ]
    optimal_exh_blind = int(ok_b.iloc[0]["exhaustiveness"]) if not ok_b.empty else int(blind_exhaustiveness_grid[-1])

    print(f"  -> Calibrated Targeted Exhaustiveness : {optimal_exh_targeted}")
    print(f"  -> Calibrated Blind Exhaustiveness    : {optimal_exh_blind}")

    # --------------------------------------------------------------------------
    # STEP 4: Multi-Seed Stochastic Reproducibility Benchmark (N Random Seeds)
    # --------------------------------------------------------------------------
    print(f"\n[3/3] Running Multi-Seed Stochastic Reproducibility (N={n_replicates} OS-entropy seeds)...")
    sys_rng = secrets.SystemRandom()
    seeds_targeted = sys_rng.sample(range(1, 2_147_483_647), n_replicates)
    seeds_blind = sys_rng.sample(range(1, 2_147_483_647), n_replicates)

    repro_rows = []
    best_targeted_pose_record = None
    best_blind_pose_record = None

    for protocol, seed_list, rec_qt, center, box, exh in [
        ("targeted", seeds_targeted, rec_t_opt, lig_info["ligand_center"], lig_info["targeted_box"], optimal_exh_targeted),
        ("blind", seeds_blind, rec_b_opt, blind_center_opt, blind_box_opt, optimal_exh_blind),
    ]:
        for rep_idx, rnd_seed in enumerate(seed_list, start=1):
            out_qt = repro_dir / f"repro_{protocol}_rep{rep_idx}_seed{rnd_seed}.pdbqt"
            out_sdf = repro_dir / f"repro_{protocol}_rep{rep_idx}_seed{rnd_seed}.sdf"
            el_s, confirmed_seed = _run_single_vina_docking(
                vina_bin=vina_bin,
                receptor_pdbqt=rec_qt,
                ligand_pdbqt=lig_info["pdbqt"],
                center=center,
                box_size=box,
                exhaustiveness=exh,
                seed=rnd_seed,
                out_pdbqt=out_qt,
            )
            df_rep = _evaluate_docked_poses(
                out_pdbqt=out_qt,
                out_sdf=out_sdf,
                receptor_pdbqt=rec_qt,
                rescorer=rescorer,
                protocol=protocol,
                primary_ref=primary_ref,
                crystal_copies=crystal_copies_ref,
                neighbor_search=neighbor_search,
                run_vinardo=run_vinardo_rescore,
            )

            m1 = df_rep.iloc[0]
            c1 = df_rep.sort_values("consensus_rank").iloc[0]

            if protocol == "targeted":
                valid_p = df_rep[df_rep["rmsd_A"] <= rmsd_threshold]
                pocket_best = valid_p.sort_values("vina_kcal").iloc[0] if not valid_p.empty else df_rep.sort_values("rmsd_A").iloc[0]
                is_repro = bool(pocket_best["rmsd_A"] <= rmsd_threshold)
                if best_targeted_pose_record is None or pocket_best["rmsd_A"] < best_targeted_pose_record["rmsd_A"]:
                    best_targeted_pose_record = {
                        "sdf": str(out_sdf),
                        "mode_idx": int(pocket_best["mode"]) - 1,
                        "rmsd_A": float(pocket_best["rmsd_A"]),
                        "vina_kcal": float(pocket_best["vina_kcal"]),
                        "seed": confirmed_seed,
                    }
            else:
                valid_p = df_rep[(df_rep["rmsd_A"] <= rmsd_threshold) | (df_rep["dist_com_A"] <= blind_com_threshold)]
                pocket_best = valid_p.sort_values("vina_kcal").iloc[0] if not valid_p.empty else df_rep.sort_values(["rmsd_A", "dist_com_A"]).iloc[0]
                is_repro = bool((pocket_best["rmsd_A"] <= rmsd_threshold) or (pocket_best["dist_com_A"] <= blind_com_threshold))
                if best_blind_pose_record is None or pocket_best["rmsd_A"] < best_blind_pose_record["rmsd_A"]:
                    best_blind_pose_record = {
                        "sdf": str(out_sdf),
                        "mode_idx": int(pocket_best["mode"]) - 1,
                        "rmsd_A": float(pocket_best["rmsd_A"]),
                        "dist_com_A": float(pocket_best["dist_com_A"]),
                        "vina_kcal": float(pocket_best["vina_kcal"]),
                        "matched_site": str(pocket_best["matched_site"]),
                        "seed": confirmed_seed,
                    }

            repro_rows.append({
                "protocol": protocol,
                "replicate": rep_idx,
                "random_seed": confirmed_seed,
                "exhaustiveness": exh,
                "runtime_s": el_s,
                "vina_mode1_kcal": float(m1["vina_kcal"]),
                "vina_mode1_rmsd_A": float(m1["rmsd_A"]),
                "consensus_top1_mode": int(c1["mode"]),
                "consensus_top1_rmsd_A": float(c1["rmsd_A"]),
                "pocket_best_mode": int(pocket_best["mode"]),
                "pocket_best_kcal": float(pocket_best["vina_kcal"]),
                "pocket_best_rmsd_A": float(pocket_best["rmsd_A"]),
                "pocket_best_dcom_A": float(pocket_best["dist_com_A"]),
                "matched_site": str(pocket_best["matched_site"]),
                "reproducible": is_repro,
            })

    df_repro_detail = pd.DataFrame(repro_rows)
    df_repro_detail.to_csv(val_dir / f"{pdb_code}_reproducibility_detail.csv", index=False)

    # Export best validated 3D poses to PDB for downstream structural visualization
    best_targeted_pdb = poses_dir / f"{pdb_code}_best_targeted_pose.pdb"
    if best_targeted_pose_record:
        suppl_t = [m for m in Chem.SDMolSupplier(best_targeted_pose_record["sdf"], removeHs=True) if m is not None]
        if best_targeted_pose_record["mode_idx"] < len(suppl_t):
            Chem.MolToPDBFile(suppl_t[best_targeted_pose_record["mode_idx"]], str(best_targeted_pdb))

    best_blind_pdb = poses_dir / f"{pdb_code}_best_blind_pose.pdb"
    if best_blind_pose_record:
        suppl_b = [m for m in Chem.SDMolSupplier(best_blind_pose_record["sdf"], removeHs=True) if m is not None]
        if best_blind_pose_record["mode_idx"] < len(suppl_b):
            Chem.MolToPDBFile(suppl_b[best_blind_pose_record["mode_idx"]], str(best_blind_pdb))

    # Build statistical summary table across replicates
    repro_summary_rows = []
    for prot in ["targeted", "blind"]:
        sub = df_repro_detail[df_repro_detail["protocol"] == prot]
        n_ok = int(sub["reproducible"].sum())
        n_vina_m1 = int((sub["vina_mode1_rmsd_A"] <= rmsd_threshold).sum())
        n_cons_m1 = int((sub["consensus_top1_rmsd_A"] <= rmsd_threshold).sum())
        repro_summary_rows.append({
            "protocol": prot,
            "exhaustiveness": int(sub["exhaustiveness"].iloc[0]),
            "replicates": len(sub),
            "pocket_success_rate_pct": round(100.0 * n_ok / len(sub), 1),
            "vina_mode1_le_2A_pct": round(100.0 * n_vina_m1 / len(sub), 1),
            "consensus_top1_le_2A_pct": round(100.0 * n_cons_m1 / len(sub), 1),
            "pocket_kcal_mean": round(float(sub["pocket_best_kcal"].mean()), 3),
            "pocket_kcal_sd": round(float(sub["pocket_best_kcal"].std(ddof=1)), 3),
            "pocket_rmsd_mean_A": round(float(sub["pocket_best_rmsd_A"].mean()), 3),
            "pocket_rmsd_sd_A": round(float(sub["pocket_best_rmsd_A"].std(ddof=1)), 3),
            "consensus_rmsd_mean_A": round(float(sub["consensus_top1_rmsd_A"].mean()), 3),
            "runtime_mean_s": round(float(sub["runtime_s"].mean()), 2),
        })

    df_repro_summary = pd.DataFrame(repro_summary_rows)
    df_repro_summary.to_csv(val_dir / f"{pdb_code}_reproducibility_summary.csv", index=False)

    # --------------------------------------------------------------------------
    # STEP 5: Final Recommended Parameters & Validation Verdict
    # --------------------------------------------------------------------------
    t_stat = df_repro_summary[df_repro_summary["protocol"] == "targeted"].iloc[0]
    b_stat = df_repro_summary[df_repro_summary["protocol"] == "blind"].iloc[0]

    targeted_valid = bool(t_stat["pocket_success_rate_pct"] >= 80.0 and t_stat["pocket_rmsd_mean_A"] <= rmsd_threshold)
    blind_valid = bool(b_stat["pocket_success_rate_pct"] >= 60.0)

    recommended_parameters = {
        "pdb_id": pdb_code,
        "native_ligand": lig_info["resname"],
        "targeted_docking": {
            "status": "VALIDATED" if targeted_valid else "REVIEW_REQUIRED",
            "chain_config": best_t_cfg,
            "chains": prep["protein_configurations"][best_t_cfg]["chains"],
            "receptor_pdb": prep["protein_configurations"][best_t_cfg]["pdb"],
            "receptor_pdbqt": rec_t_opt,
            "charge_model": best_t_charge,
            "center_xyz": lig_info["ligand_center"],
            "box_size_xyz": lig_info["targeted_box"],
            "recommended_exhaustiveness": optimal_exh_targeted,
            "scoring_function": "vina + MultiParadigmRescorer (AD4.2 + ML + PyTorch DL)",
            "pocket_success_rate_pct": float(t_stat["pocket_success_rate_pct"]),
            "vina_mode1_le_2A_pct": float(t_stat["vina_mode1_le_2A_pct"]),
            "consensus_top1_le_2A_pct": float(t_stat["consensus_top1_le_2A_pct"]),
            "mean_pocket_rmsd_A": float(t_stat["pocket_rmsd_mean_A"]),
            "mean_affinity_kcal": float(t_stat["pocket_kcal_mean"]),
        },
        "blind_docking": {
            "status": "VALIDATED" if blind_valid else "REVIEW_REQUIRED",
            "chain_config": best_b_cfg,
            "chains": prep["protein_configurations"][best_b_cfg]["chains"],
            "receptor_pdb": prep["protein_configurations"][best_b_cfg]["pdb"],
            "receptor_pdbqt": rec_b_opt,
            "charge_model": best_b_charge,
            "center_xyz": blind_center_opt,
            "box_size_xyz": blind_box_opt,
            "recommended_exhaustiveness": optimal_exh_blind,
            "scoring_function": "vina + MultiParadigmRescorer (AD4.2 + ML + PyTorch DL)",
            "pocket_success_rate_pct": float(b_stat["pocket_success_rate_pct"]),
            "mean_pocket_rmsd_A": float(b_stat["pocket_rmsd_mean_A"]),
            "mean_affinity_kcal": float(b_stat["pocket_kcal_mean"]),
        },
    }

    summary_json_path = val_dir / f"validation_summary_{pdb_code}.json"
    summary_json_path.write_text(json.dumps(recommended_parameters, indent=2), encoding="utf-8")

    validation_result = {
        "pdb_id": pdb_code,
        "workspace_dir": prep["workspace_dir"],
        "validation_dir": str(val_dir),
        "figures_dir": str(root / "figures"),
        "preparation": prep,
        "recommended_parameters": recommended_parameters,
        "best_poses": {
            "crystal_reference_pdb": str(poses_dir / f"{pdb_code}_crystal_reference.pdb"),
            "best_targeted_pdb": str(best_targeted_pdb) if best_targeted_pdb.exists() else None,
            "best_targeted_info": best_targeted_pose_record,
            "best_blind_pdb": str(best_blind_pdb) if best_blind_pdb.exists() else None,
            "best_blind_info": best_blind_pose_record,
        },
        "tables": {
            "chain_charge_benchmark": df_benchmark,
            "sweep_targeted": df_sweep_targeted,
            "sweep_targeted_all_modes": df_sweep_targeted_modes,
            "sweep_blind": df_sweep_blind,
            "sweep_blind_all_modes": df_sweep_blind_modes,
            "reproducibility_detail": df_repro_detail,
            "reproducibility_summary": df_repro_summary,
        },
        "csv_paths": {
            "chain_charge_benchmark": str(val_dir / f"{pdb_code}_chain_charge_benchmark.csv"),
            "sweep_targeted": str(val_dir / f"{pdb_code}_sweep_targeted.csv"),
            "sweep_targeted_all_modes": str(val_dir / f"{pdb_code}_sweep_targeted_all_modes.csv"),
            "sweep_blind": str(val_dir / f"{pdb_code}_sweep_blind.csv"),
            "sweep_blind_all_modes": str(val_dir / f"{pdb_code}_sweep_blind_all_modes.csv"),
            "reproducibility_detail": str(val_dir / f"{pdb_code}_reproducibility_detail.csv"),
            "reproducibility_summary": str(val_dir / f"{pdb_code}_reproducibility_summary.csv"),
            "summary_json": str(summary_json_path),
        },
    }

    print("\n" + "=" * 80)
    print(f"VALIDATION SUMMARY FOR {pdb_code} ({lig_info['resname']})")
    print("=" * 80)
    print(f"  Targeted Docking : {recommended_parameters['targeted_docking']['status']} | "
          f"Config={best_t_cfg} ({best_t_charge}) | Exh={optimal_exh_targeted} | "
          f"Pocket Success={t_stat['pocket_success_rate_pct']}% | "
          f"Vina M1<=2A: {t_stat['vina_mode1_le_2A_pct']}% -> Consensus Top1<=2A: {t_stat['consensus_top1_le_2A_pct']}%")
    print(f"  Blind Docking    : {recommended_parameters['blind_docking']['status']} | "
          f"Config={best_b_cfg} ({best_b_charge}) | Exh={optimal_exh_blind} | "
          f"Pocket Success={b_stat['pocket_success_rate_pct']}% | "
          f"Mean Pocket RMSD={b_stat['pocket_rmsd_mean_A']:.3f} A")
    print(f"  Summary JSON     : {summary_json_path}")
    print("=" * 80)

    return validation_result