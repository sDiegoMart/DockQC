"""
visualizer.py
-------------
Publication-grade (300 DPI) visualization module for AutoDock Vina validation.
Takes the output dictionary of `validate_protein(...)` and generates four
comprehensive figures in `figures/`:
  1. Chain-combination x Charge-model benchmark (Kollman vs. Gasteiger).
  2. Targeted (<= 24) and Blind (<= 128) exhaustiveness calibration curves.
  3. 3D protein-ligand superposition, active-site contact residues (<= 4.0 A),
     and energy/mode distribution histograms (Targeted & Blind).
  4. Multi-seed stochastic reproducibility and Multi-Paradigm Rescoring lift.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio.PDB import PDBParser, NeighborSearch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def _extract_protein_geometry(pdb_path: str | Path) -> tuple[dict, np.ndarray, NeighborSearch]:
    """Extract C-alpha traces per chain and heavy atoms for active-site neighbor search."""
    structure = PDBParser(QUIET=True).get_structure("rec", str(pdb_path))[0]
    chains_ca: dict[str, np.ndarray] = {}
    all_ca = []
    heavy_atoms = []

    for chain in structure:
        pts = []
        for res in chain:
            if res.id[0] == " ":
                if "CA" in res:
                    c = res["CA"].get_coord()
                    pts.append(c)
                    all_ca.append(c)
                for atom in res:
                    if atom.element != "H":
                        heavy_atoms.append(atom)
        if pts:
            chains_ca[chain.id] = np.array(pts, dtype=float)

    all_ca_arr = np.array(all_ca, dtype=float)
    return chains_ca, all_ca_arr, NeighborSearch(heavy_atoms)


def _pca_projector(reference_coords: np.ndarray):
    """Build a 2D principal-axis projection operator centered on `reference_coords`."""
    center = reference_coords.mean(axis=0)
    _, _, vt = np.linalg.svd(reference_coords - center, full_matrices=False)
    axes = vt.T

    def project(pts: np.ndarray) -> np.ndarray:
        return (pts - center) @ axes

    return project


def _draw_molecule_2d(
    ax,
    mol: Chem.Mol,
    projector,
    color: str,
    lw: float = 2.4,
    alpha: float = 0.92,
    zorder: int = 5,
    label: str | None = None,
) -> None:
    """Draw a 2D PCA projection of an RDKit molecule with bond connectivity."""
    if mol is None or mol.GetNumConformers() == 0:
        return
    pts = projector(mol.GetConformer().GetPositions())
    labeled = False
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        ax.plot(
            [pts[i, 0], pts[j, 0]],
            [pts[i, 1], pts[j, 1]],
            color=color,
            lw=lw,
            alpha=alpha,
            zorder=zorder,
            label=(label if (label and not labeled) else None),
        )
        labeled = True


def _plot_chain_and_charge_benchmark(
    df_bench: pd.DataFrame,
    pdb_id: str,
    lig_name: str,
    out_path: Path,
) -> Path:
    """Figure 1: Chain configurations x Charge model (Kollman vs. Gasteiger)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=300)
    fig.patch.set_facecolor("white")

    for row_idx, protocol in enumerate(["targeted", "blind"]):
        sub = df_bench[df_bench["protocol"] == protocol].copy()
        configs = list(dict.fromkeys(sub["chains_label"].tolist()))
        x = np.arange(len(configs))
        width = 0.36

        koll_sub = sub[sub["charge_model"] == "kollman"].set_index("chains_label").reindex(configs)
        gast_sub = sub[sub["charge_model"] == "gasteiger"].set_index("chains_label").reindex(configs)

        # Left column: Consensus Top-1 & Min Pocket RMSD (A)
        ax_rmsd = axes[row_idx, 0]
        b1 = ax_rmsd.bar(
            x - width / 2,
            koll_sub["consensus_top1_rmsd_A"],
            width,
            label="Kollman Charges (Consensus Top-1)",
            color="#1565C0",
            edgecolor="#212121",
            alpha=0.90,
        )
        b2 = ax_rmsd.bar(
            x + width / 2,
            gast_sub["consensus_top1_rmsd_A"],
            width,
            label="Gasteiger Charges (Consensus Top-1)",
            color="#EF6C00",
            edgecolor="#212121",
            alpha=0.90,
        )
        ax_rmsd.axhline(2.0, color="#2E7D32", ls="--", lw=1.5, label="Validation Threshold (2.0 Å)")
        ax_rmsd.set_xticks(x)
        ax_rmsd.set_xticklabels(configs, fontsize=8.8, fontweight="bold")
        ax_rmsd.set_ylabel("In-Situ RMSD (Å)", fontsize=9.5, fontweight="bold")
        ax_rmsd.set_title(
            f"{protocol.capitalize()} Docking: Structural Accuracy by Chain Setup & Charge Model",
            fontsize=10.3,
            fontweight="bold",
        )
        ax_rmsd.grid(axis="y", ls=":", alpha=0.6)
        ax_rmsd.legend(fontsize=8.0, frameon=True)

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if not np.isnan(h):
                    ax_rmsd.text(
                        bar.get_x() + bar.get_width() / 2,
                        h + 0.12,
                        f"{h:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.6,
                        fontweight="bold",
                    )

        # Right column: AD4 Electrostatic Energy (kcal/mol) & DL Pose Confidence
        ax_elec = axes[row_idx, 1]
        ax_conf = ax_elec.twinx()

        e1 = ax_elec.bar(
            x - width / 2,
            koll_sub["ad4_elec_top1_kcal"],
            width,
            label="Kollman AD4 Electrostatics (kcal/mol)",
            color="#283593",
            alpha=0.82,
        )
        e2 = ax_elec.bar(
            x + width / 2,
            gast_sub["ad4_elec_top1_kcal"],
            width,
            label="Gasteiger AD4 Electrostatics (kcal/mol)",
            color="#F57C00",
            alpha=0.82,
        )
        ax_elec.axhline(0.0, color="#616161", lw=1.0)
        ax_conf.plot(
            x - width / 2,
            koll_sub["dl_confidence_top1"],
            marker="o",
            color="#00838F",
            lw=2.0,
            label="Kollman DL Pose Confidence",
        )
        ax_conf.plot(
            x + width / 2,
            gast_sub["dl_confidence_top1"],
            marker="s",
            color="#AD1457",
            lw=2.0,
            label="Gasteiger DL Pose Confidence",
        )
        ax_conf.set_ylim(0.0, 1.12)
        ax_elec.set_xticks(x)
        ax_elec.set_xticklabels(configs, fontsize=8.8, fontweight="bold")
        ax_elec.set_ylabel("AD4.2 Electrostatic Term (kcal/mol)", fontsize=9.2, fontweight="bold")
        ax_conf.set_ylabel("PyTorch DL Pose Confidence [0–1]", fontsize=9.2, fontweight="bold", color="#006064")
        ax_elec.set_title(
            f"{protocol.capitalize()} Docking: Electrostatics & Deep Learning Pose Confidence",
            fontsize=10.3,
            fontweight="bold",
        )
        ax_elec.grid(axis="y", ls=":", alpha=0.6)

        handles1, labels1 = ax_elec.get_legend_handles_labels()
        handles2, labels2 = ax_conf.get_legend_handles_labels()
        ax_elec.legend(handles1 + handles2, labels1 + labels2, fontsize=7.5, loc="upper right", frameon=True)

    fig.suptitle(
        f"Chain-Combination & Electrostatic Charge Model Benchmark ({pdb_id} | Ligand: {lig_name})\n"
        "Comparison of Isolated Primary Chain vs. Multi-Chain Complexes under Kollman and Gasteiger Partial Charges",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_exhaustiveness_calibration(
    df_sweep_t: pd.DataFrame,
    df_sweep_b: pd.DataFrame,
    pdb_id: str,
    lig_name: str,
    opt_exh_t: int,
    opt_exh_b: int,
    out_path: Path,
) -> Path:
    """Figure 2: Targeted (<= 24) and Blind (<= 128) exhaustiveness calibration sweeps."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Targeted Sweep
    ax1 = axes[0]
    ax1_t = ax1.twinx()
    ax1.plot(
        df_sweep_t["exhaustiveness"],
        df_sweep_t["vina_mode1_rmsd_A"],
        marker="o",
        lw=2.0,
        color="#90A4AE",
        ls="--",
        label="Vina Mode-1 RMSD (Å)",
    )
    ax1.plot(
        df_sweep_t["exhaustiveness"],
        df_sweep_t["consensus_top1_rmsd_A"],
        marker="s",
        lw=2.4,
        color="#2E7D32",
        label="Consensus Top-1 RMSD (Å)",
    )
    ax1.axhline(2.0, color="#1B5E20", ls=":", lw=1.5, label="2.0 Å Threshold")
    ax1.axvline(opt_exh_t, color="#D32F2F", ls="--", lw=1.6, label=f"Calibrated Exh = {opt_exh_t}")
    ax1_t.bar(
        df_sweep_t["exhaustiveness"],
        df_sweep_t["runtime_s"],
        width=1.6,
        color="#1565C0",
        alpha=0.18,
        label="Runtime (s)",
    )
    ax1.set_xlabel("Vina Exhaustiveness (Targeted Sweep <= 24)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("In-Situ RMSD (Å)", fontsize=9.5, fontweight="bold")
    ax1_t.set_ylabel("Runtime per Run (s)", fontsize=9.2, fontweight="bold", color="#1565C0")
    ax1.set_title("A. Targeted Redocking Exhaustiveness Calibration", fontsize=10.5, fontweight="bold")
    ax1.grid(True, ls=":", alpha=0.6)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_t.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right", frameon=True)

    # Panel B: Blind Sweep
    ax2 = axes[1]
    ax2_t = ax2.twinx()
    ax2.plot(
        df_sweep_b["exhaustiveness"],
        df_sweep_b["best_pocket_rmsd_A"],
        marker="o",
        lw=2.4,
        color="#1565C0",
        label="Best Pocket Pose RMSD (Å)",
    )
    ax2.plot(
        df_sweep_b["exhaustiveness"],
        df_sweep_b["best_pocket_dcom_A"],
        marker="^",
        lw=2.0,
        color="#7B1FA2",
        label="Best Pocket Centroid ΔCOM (Å)",
    )
    ax2.axhline(2.0, color="#2E7D32", ls=":", lw=1.4, label="2.0 Å RMSD Cutoff")
    ax2.axhline(5.0, color="#6A1B9A", ls=":", lw=1.4, label="5.0 Å Pocket COM Cutoff")
    ax2.axvline(opt_exh_b, color="#D32F2F", ls="--", lw=1.6, label=f"Calibrated Exh = {opt_exh_b}")
    ax2_t.plot(
        df_sweep_b["exhaustiveness"],
        df_sweep_b["runtime_s"],
        marker="d",
        lw=1.7,
        ls="--",
        color="#EF6C00",
        label="Runtime (s)",
    )
    ax2.set_xlabel("Vina Exhaustiveness (Blind Sweep <= 128)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Geometric Deviation (Å)", fontsize=9.5, fontweight="bold")
    ax2_t.set_ylabel("Runtime per Run (s)", fontsize=9.2, fontweight="bold", color="#EF6C00")
    ax2.set_title("B. Blind Redocking Exhaustiveness Calibration", fontsize=10.5, fontweight="bold")
    ax2.grid(True, ls=":", alpha=0.6)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper right", frameon=True)

    fig.suptitle(
        f"Exhaustiveness Calibration Curves ({pdb_id} | Ligand: {lig_name})\n"
        "Accuracy vs. Computational Cost Trade-Off for Targeted and Blind Docking",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_3d_pocket_and_histograms(
    validation_result: dict,
    out_path: Path,
) -> Path:
    """
    Figure 3: 2x3 panel displaying:
      Row 1 (Targeted): Full protein placement | Active-site residues (<= 4.0 A) | Mode energy histogram
      Row 2 (Blind)   : Full protein placement | Active-site residues (<= 4.0 A) | Mode energy histogram
    """
    pdb_id = validation_result["pdb_id"]
    rec_params = validation_result["recommended_parameters"]
    lig_name = rec_params["native_ligand"]
    best_poses = validation_result["best_poses"]
    tables = validation_result["tables"]

    mol_crystal = Chem.MolFromPDBFile(best_poses["crystal_reference_pdb"], removeHs=True)
    coords_crystal = mol_crystal.GetConformer().GetPositions()
    proj_local = _pca_projector(coords_crystal)

    fig, axes = plt.subplots(2, 3, figsize=(19.0, 11.4), dpi=300)
    fig.patch.set_facecolor("white")

    row_specs = [
        (
            "targeted",
            "Targeted Redocking",
            rec_params["targeted_docking"]["receptor_pdb"],
            best_poses.get("best_targeted_pdb"),
            best_poses.get("best_targeted_info") or {},
            tables["sweep_targeted_all_modes"],
            "#2E7D32",
        ),
        (
            "blind",
            "Blind Redocking",
            rec_params["blind_docking"]["receptor_pdb"],
            best_poses.get("best_blind_pdb"),
            best_poses.get("best_blind_info") or {},
            tables["sweep_blind_all_modes"],
            "#1565C0",
        ),
    ]

    for row_idx, (prot_key, prot_title, rec_pdb, pose_pdb, pose_info, df_modes, accent_color) in enumerate(row_specs):
        chains_ca, all_ca, neighbor_search = _extract_protein_geometry(rec_pdb)
        proj_global = _pca_projector(all_ca)
        mol_pred = Chem.MolFromPDBFile(pose_pdb, removeHs=True) if pose_pdb else None
        coords_pred = mol_pred.GetConformer().GetPositions() if mol_pred is not None else coords_crystal

        rmsd_val = pose_info.get("rmsd_A", np.nan)
        aff_val = pose_info.get("vina_kcal", np.nan)

        # Column 1: Full protein 3D trace + ligand placement
        ax_glob = axes[row_idx, 0]
        ax_glob.set_facecolor("#F8F9FA")
        for _, pts_ca in chains_ca.items():
            p = proj_global(pts_ca)
            ax_glob.plot(p[:, 0], p[:, 1], color="#CFD8DC", lw=1.4, alpha=0.85, zorder=1)

        _draw_molecule_2d(ax_glob, mol_crystal, proj_global, "#EF6C00", lw=2.8, zorder=5, label=f"Crystal {lig_name}")
        _draw_molecule_2d(
            ax_glob,
            mol_pred,
            proj_global,
            accent_color,
            lw=2.5,
            zorder=6,
            label=f"Validated Pose (RMSD {rmsd_val:.2f} Å)",
        )
        ax_glob.set_aspect("equal")
        ax_glob.set_xticks([])
        ax_glob.set_yticks([])
        ax_glob.legend(loc="lower right", fontsize=7.6, frameon=True)
        ax_glob.set_title(
            f"{prot_title}: Global Protein Placement\n(Chains: {'+'.join(rec_params[f'{prot_key}_docking']['chains'])})",
            fontsize=10.0,
            fontweight="bold",
        )

        # Column 2: Active-site pocket zoom with surrounding residues (<= 4.0 A)
        ax_pock = axes[row_idx, 1]
        ax_pock.set_facecolor("#FAFAFA")
        contact_residues = {}
        for pt in np.vstack([coords_crystal, coords_pred]):
            for atom in neighbor_search.search(pt, 4.0, level="A"):
                res = atom.get_parent()
                contact_residues[(res.get_parent().id, int(res.id[1]), res.get_resname().strip())] = res

        for (_, resnum, resname), res_obj in contact_residues.items():
            pts_r = np.array([a.get_coord() for a in res_obj.get_atoms() if a.element != "H"])
            if len(pts_r) == 0:
                continue
            pr = proj_local(pts_r)
            for i in range(len(pr)):
                for j in range(i + 1, len(pr)):
                    if np.linalg.norm(pts_r[i] - pts_r[j]) <= 1.75:
                        ax_pock.plot([pr[i, 0], pr[j, 0]], [pr[i, 1], pr[j, 1]], color="#90A4AE", lw=1.1, alpha=0.72, zorder=2)
            cen_r = pr.mean(axis=0)
            ax_pock.text(
                cen_r[0],
                cen_r[1],
                f"{resname}-{resnum}",
                fontsize=6.6,
                fontweight="bold",
                color="#263238",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#CFD8DC", alpha=0.86),
                zorder=7,
            )

        _draw_molecule_2d(ax_pock, mol_crystal, proj_local, "#EF6C00", lw=3.1, zorder=5, label=f"Crystal {lig_name}")
        _draw_molecule_2d(
            ax_pock,
            mol_pred,
            proj_local,
            accent_color,
            lw=2.4,
            zorder=6,
            label=f"Best Pose ({aff_val:.2f} kcal/mol | {rmsd_val:.2f} Å)",
        )
        ax_pock.margins(0.16)
        ax_pock.set_aspect("equal")
        ax_pock.set_xticks([])
        ax_pock.set_yticks([])
        ax_pock.legend(loc="lower right", fontsize=7.5, frameon=True)
        ax_pock.set_title(
            f"{prot_title}: Binding Pocket Superposition\n(Contact Residues <= 4.0 Å, n={len(contact_residues)})",
            fontsize=10.0,
            fontweight="bold",
        )

        # Column 3: Energy & Mode distribution histogram
        ax_hist = axes[row_idx, 2]
        if prot_key == "targeted":
            in_pocket = df_modes[df_modes["rmsd_A"] <= 2.0]["vina_kcal"]
            out_pocket = df_modes[df_modes["rmsd_A"] > 2.0]["vina_kcal"]
            labels_h = [f"Native Pocket RMSD <= 2.0 Å (n={len(in_pocket)})", f"Alternative Poses > 2.0 Å (n={len(out_pocket)})"]
        else:
            in_pocket = df_modes[(df_modes["rmsd_A"] <= 2.0) | (df_modes["dist_com_A"] <= 5.0)]["vina_kcal"]
            out_pocket = df_modes[(df_modes["rmsd_A"] > 2.0) & (df_modes["dist_com_A"] > 5.0)]["vina_kcal"]
            labels_h = [f"Crystal Pocket ΔCOM <= 5.0 Å (n={len(in_pocket)})", f"Peripheral Cavities (n={len(out_pocket)})"]

        bins = np.linspace(df_modes["vina_kcal"].min() - 0.2, df_modes["vina_kcal"].max() + 0.2, 18)
        ax_hist.hist(
            [in_pocket, out_pocket],
            bins=bins,
            stacked=True,
            color=[accent_color, "#CE93D8"],
            edgecolor="white",
            label=labels_h,
        )
        if not np.isnan(aff_val):
            ax_hist.axvline(
                aff_val,
                color="#D32F2F",
                ls="--",
                lw=1.8,
                label=f"Selected Pose ({aff_val:.2f} kcal/mol)",
            )
        ax_hist.set_xlabel("AutoDock Vina Binding Affinity (kcal/mol)", fontsize=9.5, fontweight="bold")
        ax_hist.set_ylabel("Frequency (Number of Poses / Modes)", fontsize=9.5, fontweight="bold")
        ax_hist.set_title(
            f"{prot_title}: Energy & Mode Histogram\n(All Exhaustiveness Sweep Modes, N={len(df_modes)})",
            fontsize=10.0,
            fontweight="bold",
        )
        ax_hist.grid(axis="y", ls=":", alpha=0.6)
        ax_hist.legend(fontsize=7.6, frameon=True)

    fig.suptitle(
        f"Structural Validation & Energy Landscape ({pdb_id} | Native Ligand: {lig_name})\n"
        "[Orange] Experimental Crystal Conformation   |   [Green/Blue] Validated Redocking Conformation",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_reproducibility_and_rescoring(
    df_repro: pd.DataFrame,
    df_summary: pd.DataFrame,
    pdb_id: str,
    lig_name: str,
    out_path: Path,
) -> Path:
    """Figure 4: Multi-seed stochastic reproducibility & Multi-Paradigm Rescoring Top-1 lift."""
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.6), dpi=300)
    fig.patch.set_facecolor("white")

    sub_t = df_repro[df_repro["protocol"] == "targeted"].reset_index(drop=True)
    sub_b = df_repro[df_repro["protocol"] == "blind"].reset_index(drop=True)
    n_reps = len(sub_t)
    x_reps = np.arange(1, n_reps + 1)
    x_labels = [f"Rep {i}\nSeed {sub_t.loc[i-1, 'random_seed']}" for i in x_reps]

    # Panel A: Binding Affinity Stability across OS-Entropy Random Seeds
    ax1 = axes[0]
    ax1.plot(
        x_reps,
        sub_t["pocket_best_kcal"],
        marker="o",
        lw=2.2,
        ms=7,
        color="#2E7D32",
        label=f"Targeted: {sub_t['pocket_best_kcal'].mean():.2f} ± {sub_t['pocket_best_kcal'].std(ddof=1):.2f} kcal/mol",
    )
    ax1.plot(
        x_reps,
        sub_b["pocket_best_kcal"],
        marker="s",
        lw=2.2,
        ms=7,
        color="#1565C0",
        label=f"Blind: {sub_b['pocket_best_kcal'].mean():.2f} ± {sub_b['pocket_best_kcal'].std(ddof=1):.2f} kcal/mol",
    )
    ax1.set_xticks(x_reps)
    ax1.set_xticklabels(x_labels, fontsize=7.6)
    ax1.set_ylabel("Pocket Binding Affinity (kcal/mol)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Multi-Seed Affinity Reproducibility\n(Independent Monte Carlo Trajectories)", fontsize=10.2, fontweight="bold")
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(fontsize=8.0, frameon=True)

    # Panel B: Geometric Reproducibility (Targeted Vina M1 vs Consensus Top-1 vs Blind COM)
    ax2 = axes[1]
    ax2.plot(
        x_reps,
        sub_t["vina_mode1_rmsd_A"],
        marker="x",
        ls="--",
        lw=1.8,
        ms=7,
        color="#C62828",
        label="Targeted Vina Mode-1 RMSD (Å)",
    )
    ax2.plot(
        x_reps,
        sub_t["consensus_top1_rmsd_A"],
        marker="o",
        lw=2.3,
        ms=7,
        color="#2E7D32",
        label="Targeted Consensus Top-1 RMSD (Å)",
    )
    ax2.plot(
        x_reps,
        sub_b["pocket_best_dcom_A"],
        marker="s",
        lw=2.1,
        ms=7,
        color="#1565C0",
        label="Blind Pocket Centroid ΔCOM (Å)",
    )
    ax2.axhline(2.0, color="#2E7D32", ls=":", lw=1.4, label="2.0 Å RMSD Cutoff")
    ax2.axhline(5.0, color="#1565C0", ls=":", lw=1.4, label="5.0 Å Blind Pocket Cutoff")
    ax2.set_xticks(x_reps)
    ax2.set_xticklabels(x_labels, fontsize=7.6)
    ax2.set_ylabel("Geometric Deviation (Å)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Geometric Convergence Across Random Seeds\n(Rescoring Rescue of Pose #1 Orientation)", fontsize=10.2, fontweight="bold")
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(fontsize=7.5, frameon=True)

    # Panel C: Success Rate Lift (Raw Vina Pose #1 vs Multi-Paradigm AD4+ML+DL Rescoring)
    ax3 = axes[2]
    t_row = df_summary[df_summary["protocol"] == "targeted"].iloc[0]
    b_row = df_summary[df_summary["protocol"] == "blind"].iloc[0]

    categories = [
        "Targeted\nVina Mode-1\n(<= 2.0 Å)",
        "Targeted\nConsensus Top-1\n(AD4+ML+DL <= 2.0 Å)",
        "Targeted\nPocket Ensemble\n(<= 2.0 Å)",
        "Blind\nPocket Recovery\n(ΔCOM <= 5.0 Å)",
    ]
    rates = [
        float(t_row["vina_mode1_le_2A_pct"]),
        float(t_row["consensus_top1_le_2A_pct"]),
        float(t_row["pocket_success_rate_pct"]),
        float(b_row["pocket_success_rate_pct"]),
    ]
    colors = ["#EF5350", "#2E7D32", "#43A047", "#1565C0"]
    bars = ax3.bar(categories, rates, color=colors, edgecolor="#212121", width=0.55, alpha=0.90)
    ax3.set_ylim(0, 115)
    ax3.set_ylabel("Replicate Success Rate (%)", fontsize=9.5, fontweight="bold")
    ax3.set_title("C. Pose #1 Success Rate Lift via ML/DL & Physics Rescoring", fontsize=10.2, fontweight="bold")
    ax3.tick_params(axis="x", labelsize=8.0)
    ax3.grid(axis="y", ls=":", alpha=0.6)

    for bar, val in zip(bars, rates):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.5,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )

    fig.suptitle(
        f"Stochastic Reproducibility & Multi-Paradigm Rescoring Impact ({pdb_id} | Ligand: {lig_name})",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_validation_figures(
    validation_result: dict,
    figures_dir: str | Path | None = None,
) -> dict[str, str]:
    """
    Second public library entry point: generate all four 300 DPI validation figures
    from the dictionary returned by `validate_protein(...)`.

    Returns
    -------
    dict[str, str]
        Mapping of figure identifiers to their saved 300 DPI PNG paths.
    """
    pdb_id = validation_result["pdb_id"]
    rec_params = validation_result["recommended_parameters"]
    lig_name = rec_params["native_ligand"]
    tables = validation_result["tables"]

    out_dir = Path(figures_dir).resolve() if figures_dir else Path(validation_result["figures_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fig1_path = out_dir / f"{pdb_id}_fig1_chain_kollman_vs_gasteiger_300dpi.png"
    fig2_path = out_dir / f"{pdb_id}_fig2_exhaustiveness_calibration_300dpi.png"
    fig3_path = out_dir / f"{pdb_id}_fig3_3d_pocket_and_energy_histograms_300dpi.png"
    fig4_path = out_dir / f"{pdb_id}_fig4_reproducibility_and_rescoring_300dpi.png"

    _plot_chain_and_charge_benchmark(
        df_bench=tables["chain_charge_benchmark"],
        pdb_id=pdb_id,
        lig_name=lig_name,
        out_path=fig1_path,
    )
    _plot_exhaustiveness_calibration(
        df_sweep_t=tables["sweep_targeted"],
        df_sweep_b=tables["sweep_blind"],
        pdb_id=pdb_id,
        lig_name=lig_name,
        opt_exh_t=rec_params["targeted_docking"]["recommended_exhaustiveness"],
        opt_exh_b=rec_params["blind_docking"]["recommended_exhaustiveness"],
        out_path=fig2_path,
    )
    _plot_3d_pocket_and_histograms(
        validation_result=validation_result,
        out_path=fig3_path,
    )
    _plot_reproducibility_and_rescoring(
        df_repro=tables["reproducibility_detail"],
        df_summary=tables["reproducibility_summary"],
        pdb_id=pdb_id,
        lig_name=lig_name,
        out_path=fig4_path,
    )

    generated = {
        "chain_charge_benchmark_300dpi": str(fig1_path),
        "exhaustiveness_calibration_300dpi": str(fig2_path),
        "pocket_and_energy_histograms_300dpi": str(fig3_path),
        "reproducibility_and_rescoring_300dpi": str(fig4_path),
    }

    print("\n[OK] Generated 300 DPI validation figures:")
    for key, path_str in generated.items():
        print(f"  - {key:<36}: {path_str}")

    return generated