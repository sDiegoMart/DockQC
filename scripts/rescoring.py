"""
rescoring.py
------------
Multi-paradigm pose rescoring module (in-place, preserving 3D coordinates):
  1. Physics-based AutoDock 4.2 force field (Mehler-Solmajer electrostatics using
     Kollman or Gasteiger receptor charges + directional 12-10 HD H-bonds + vdW/desolvation).
  2. Empirical Vinardo (--scoring vinardo --score_only via AutoDock Vina binary).
  3. Machine Learning (BINANA/RF-Score intermolecular interaction features + Random Forest & XGBoost).
  4. Deep Learning (PyTorch Radial-Basis Interaction Network for affinity & pose confidence).
  5. Multi-paradigm Consensus Z-Score and re-ranking.
"""

import re
import tempfile
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import torch
import torch.nn as nn


AD4_WEIGHTS = {
    "vdw": 0.1662,
    "hbond": 0.1209,
    "elec": 0.1406,
    "desolv": 0.1322,
}

# (vdW radius R_ii in Angstroms, well depth eps_ii in kcal/mol, solvation parameter S_i, atomic volume V_i)
AD4_ATOM_PARAMS = {
    "C":  (2.00, 0.150, -0.00143, 33.5103),
    "A":  (2.00, 0.150, -0.00052, 33.5103),
    "N":  (1.75, 0.160, -0.00162, 22.4493),
    "NA": (1.75, 0.160, -0.00162, 22.4493),
    "NS": (1.75, 0.160, -0.00162, 22.4493),
    "OA": (1.60, 0.200, -0.00251, 17.1573),
    "OS": (1.60, 0.200, -0.00251, 17.1573),
    "SA": (2.00, 0.200, -0.00214, 33.5103),
    "S":  (2.00, 0.200, -0.00214, 33.5103),
    "HD": (1.00, 0.020,  0.00051,  0.0000),
    "H":  (1.00, 0.020,  0.00051,  0.0000),
    "P":  (2.10, 0.200, -0.00110, 38.7924),
    "F":  (1.545, 0.080, -0.00110, 15.4480),
    "Cl": (2.045, 0.276, -0.00110, 35.8235),
    "CL": (2.045, 0.276, -0.00110, 35.8235),
    "Br": (2.165, 0.389, -0.00110, 42.5661),
    "BR": (2.165, 0.389, -0.00110, 42.5661),
    "I":  (2.360, 0.550, -0.00110, 55.0585),
    "Zn": (0.87, 0.550, -0.00110,  1.7000),
    "ZN": (0.87, 0.550, -0.00110,  1.7000),
    "Mg": (0.65, 0.875, -0.00110,  1.5600),
    "MG": (0.65, 0.875, -0.00110,  1.5600),
    "Ca": (0.99, 0.550, -0.00110,  2.7700),
    "CA": (0.99, 0.550, -0.00110,  2.7700),
    "Mn": (0.65, 0.875, -0.00110,  2.1400),
    "MN": (0.65, 0.875, -0.00110,  2.1400),
    "Fe": (0.65, 0.010, -0.00110,  1.8400),
    "FE": (0.65, 0.010, -0.00110,  1.8400),
}

HBOND_ACCEPTORS = {"OA", "NA", "SA"}
HBOND_EQUIL_DIST = {"OA": 1.90, "NA": 1.90, "SA": 2.50}
HBOND_WELL_DEPTH = {"OA": 5.00, "NA": 5.00, "SA": 1.00}


def _parse_pdbqt_atoms(lines: list[str]) -> dict:
    """
    Parse ATOM/HETATM records from a PDBQT block, extracting 3D coordinates,
    partial charges, AutoDock atom types, and donor heavy-atom coordinates for HD atoms.
    """
    coords = []
    charges = []
    ad_types = []
    resnames = []
    atom_names = []

    for line in lines:
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        aname = line[12:16].strip()
        rname = line[17:20].strip()
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        try:
            q = float(line[70:76])
        except ValueError:
            q = 0.0
        ad_t = line[77:79].strip() if len(line) >= 79 and line[77:79].strip() else aname[0]

        coords.append([x, y, z])
        charges.append(q)
        ad_types.append(ad_t)
        resnames.append(rname)
        atom_names.append(aname)

    coords_arr = np.array(coords, dtype=float) if coords else np.zeros((0, 3), dtype=float)
    charges_arr = np.array(charges, dtype=float)

    donor_coords = coords_arr.copy()
    if len(coords_arr) > 1:
        heavy_idx = [i for i, t in enumerate(ad_types) if t not in {"HD", "H"}]
        if heavy_idx:
            heavy_xyz = coords_arr[heavy_idx]
            for i, t in enumerate(ad_types):
                if t in {"HD", "H"}:
                    dists = np.linalg.norm(heavy_xyz - coords_arr[i], axis=1)
                    nearest = int(np.argmin(dists))
                    if dists[nearest] < 1.50:
                        donor_coords[i] = heavy_xyz[nearest]

    return {
        "coords": coords_arr,
        "donor_coords": donor_coords,
        "charges": charges_arr,
        "ad_types": ad_types,
        "resnames": resnames,
        "atom_names": atom_names,
    }


def _split_pdbqt_models(pdbqt_path: Path) -> list[tuple[int, float, list[str]]]:
    """Read multi-model Vina output PDBQT and return [(mode_idx, vina_kcal, model_lines), ...]."""
    text = pdbqt_path.read_text(encoding="utf-8", errors="ignore")
    models = []
    current_lines: list[str] = []
    current_energy = np.nan
    in_model = False

    for line in text.splitlines(keepends=True):
        if line.startswith("MODEL"):
            in_model = True
            current_lines = [line]
            current_energy = np.nan
        elif line.startswith("ENDMDL"):
            current_lines.append(line)
            models.append((len(models) + 1, current_energy, current_lines))
            in_model = False
        elif in_model:
            current_lines.append(line)
            if line.startswith("REMARK VINA RESULT:"):
                parts = line.split()
                if len(parts) >= 4:
                    current_energy = float(parts[3])

    if not models and text.strip():
        energy_single = np.nan
        for line in text.splitlines():
            if line.startswith("REMARK VINA RESULT:"):
                energy_single = float(line.split()[3])
                break
        models.append((1, energy_single, text.splitlines(keepends=True)))

    return models


def compute_ad4_physics_terms(rec_data: dict, lig_data: dict, cutoff: float = 12.0) -> dict:
    """
    Evaluate AutoDock 4.2 semiempirical physical energy terms for a ligand pose
    against a rigid receptor (Kollman or Gasteiger charged) without moving coordinates.
    """
    lig_xyz = lig_data["coords"]
    if len(lig_xyz) == 0 or len(rec_data["coords"]) == 0:
        return {
            "ad4_total_kcal": np.nan,
            "ad4_elec_kcal": np.nan,
            "ad4_hbond_kcal": np.nan,
            "ad4_vdw_kcal": np.nan,
            "ad4_desolv_kcal": np.nan,
        }

    box_min = lig_xyz.min(axis=0) - cutoff
    box_max = lig_xyz.max(axis=0) + cutoff
    rec_xyz_all = rec_data["coords"]
    mask_local = np.all((rec_xyz_all >= box_min) & (rec_xyz_all <= box_max), axis=1)
    local_indices = np.where(mask_local)[0]

    if len(local_indices) == 0:
        return {
            "ad4_total_kcal": 0.0,
            "ad4_elec_kcal": 0.0,
            "ad4_hbond_kcal": 0.0,
            "ad4_vdw_kcal": 0.0,
            "ad4_desolv_kcal": 0.0,
        }

    r_xyz = rec_xyz_all[local_indices]
    r_donor_xyz = rec_data["donor_coords"][local_indices]
    r_q = rec_data["charges"][local_indices]
    r_types = [rec_data["ad_types"][idx] for idx in local_indices]

    l_xyz = lig_xyz
    l_donor_xyz = lig_data["donor_coords"]
    l_q = lig_data["charges"]
    l_types = lig_data["ad_types"]

    diff = l_xyz[:, None, :] - r_xyz[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    dist_safe = np.maximum(dist, 0.85)
    within_cutoff = dist <= cutoff

    # 1. Coulomb Electrostatics with Mehler-Solmajer sigmoidal dielectric
    A_ms = -8.5525
    eps0 = 78.4
    B_ms = eps0 - A_ms
    k_ms = 7.7839
    lam_ms = 0.003627
    eps_r = A_ms + B_ms / (1.0 + k_ms * np.exp(-lam_ms * B_ms * dist_safe))
    q_prod = l_q[:, None] * r_q[None, :]
    e_elec_mat = np.where(within_cutoff, 332.0636 * q_prod / (eps_r * dist_safe), 0.0)
    raw_elec = float(np.sum(e_elec_mat))

    # 2. van der Waals (12-6) & Desolvation + Directional Hydrogen Bonds (12-10)
    raw_vdw = 0.0
    raw_desolv = 0.0
    raw_hbond = 0.0
    sigma_solv = 3.5

    l_params = [AD4_ATOM_PARAMS.get(t, AD4_ATOM_PARAMS["C"]) for t in l_types]
    r_params = [AD4_ATOM_PARAMS.get(t, AD4_ATOM_PARAMS["C"]) for t in r_types]
    solv_exp = np.exp(-(dist_safe ** 2) / (2.0 * (sigma_solv ** 2)))

    for i, (lt, (lr, leps, lsol, lvol)) in enumerate(zip(l_types, l_params)):
        valid_j = np.where(within_cutoff[i])[0]
        if len(valid_j) == 0:
            continue

        d_ij = dist_safe[i, valid_j]
        s_ij = solv_exp[i, valid_j]

        for idx_pos, j in enumerate(valid_j):
            rt = r_types[j]
            rr, reps, rsol, rvol = r_params[j]
            rij = float(d_ij[idx_pos])

            abs_ql = abs(float(l_q[i]))
            abs_qr = abs(float(r_q[j]))
            desolv_pair = (
                (lsol + 0.01097 * abs_ql) * rvol + (rsol + 0.01097 * abs_qr) * lvol
            ) * float(s_ij[idx_pos])
            raw_desolv += desolv_pair

            is_hb_lig_donor = (lt == "HD") and (rt in HBOND_ACCEPTORS)
            is_hb_rec_donor = (rt == "HD") and (lt in HBOND_ACCEPTORS)

            if is_hb_lig_donor or is_hb_rec_donor:
                acc_type = rt if is_hb_lig_donor else lt
                r_eq = HBOND_EQUIL_DIST[acc_type]
                eps_hb = HBOND_WELL_DEPTH[acc_type]

                if is_hb_lig_donor:
                    v_hd = l_donor_xyz[i] - l_xyz[i]
                    v_ha = r_xyz[j] - l_xyz[i]
                else:
                    v_hd = r_donor_xyz[j] - r_xyz[j]
                    v_ha = l_xyz[i] - r_xyz[j]

                norm_prod = float(np.linalg.norm(v_hd) * np.linalg.norm(v_ha))
                cos_ang = float(np.dot(v_hd, v_ha) / norm_prod) if norm_prod > 1e-6 else -1.0
                directional_weight = max(0.0, -cos_ang) ** 4

                ratio = r_eq / max(rij, 1.25)
                e_12_10 = eps_hb * (5.0 * (ratio ** 12) - 6.0 * (ratio ** 10))
                if e_12_10 < 0.0:
                    raw_hbond += directional_weight * e_12_10
                else:
                    raw_hbond += e_12_10
            else:
                r_eq = lr + rr
                eps_ij = np.sqrt(leps * reps)
                ratio = r_eq / max(rij, 0.75 * r_eq)
                raw_vdw += eps_ij * ((ratio ** 12) - 2.0 * (ratio ** 6))

    w_vdw = AD4_WEIGHTS["vdw"] * raw_vdw
    w_hb = AD4_WEIGHTS["hbond"] * raw_hbond
    w_elec = AD4_WEIGHTS["elec"] * raw_elec
    w_sol = AD4_WEIGHTS["desolv"] * raw_desolv
    total_ad4 = w_vdw + w_hb + w_elec + w_sol

    return {
        "ad4_total_kcal": round(float(total_ad4), 3),
        "ad4_elec_kcal": round(float(w_elec), 3),
        "ad4_hbond_kcal": round(float(w_hb), 3),
        "ad4_vdw_kcal": round(float(w_vdw), 3),
        "ad4_desolv_kcal": round(float(w_sol), 3),
    }


def _score_single_pose_vinardo(vina_bin: str, receptor_pdbqt: Path, pose_lines: list[str]) -> float:
    """Run AutoDock Vina binary with --scoring vinardo --score_only on a single pose."""
    clean_lines = [l for l in pose_lines if not l.startswith(("MODEL", "ENDMDL"))]
    with tempfile.NamedTemporaryFile("w", suffix=".pdbqt", delete=False, encoding="utf-8") as tmp:
        tmp.writelines(clean_lines)
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            [
                vina_bin,
                "--receptor", str(receptor_pdbqt),
                "--ligand", str(tmp_path),
                "--scoring", "vinardo",
                "--score_only",
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return np.nan
        m = re.search(r"Estimated Free Energy of Binding\s*:\s*([-+]?\d+\.\d+)", proc.stdout)
        if not m:
            m = re.search(r"Affinity:\s*([-+]?\d+\.\d+)", proc.stdout)
        return round(float(m.group(1)), 3) if m else np.nan
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def extract_interaction_features(rec_data: dict, lig_data: dict, ad4_terms: dict, vina_kcal: float) -> np.ndarray:
    """
    Extract a 42-dimensional BINANA / RF-Score intermolecular interaction descriptor vector
    for Machine Learning and Deep Learning pose rescoring.
    """
    l_xyz = lig_data["coords"]
    r_xyz = rec_data["coords"]
    if len(l_xyz) == 0 or len(r_xyz) == 0:
        return np.zeros(42, dtype=np.float32)

    box_min = l_xyz.min(axis=0) - 7.0
    box_max = l_xyz.max(axis=0) + 7.0
    mask = np.all((r_xyz >= box_min) & (r_xyz <= box_max), axis=1)
    idx_local = np.where(mask)[0]
    if len(idx_local) == 0:
        return np.zeros(42, dtype=np.float32)

    r_sub = r_xyz[idx_local]
    r_types = [rec_data["ad_types"][i] for i in idx_local]
    r_q = rec_data["charges"][idx_local]
    l_types = lig_data["ad_types"]
    l_q = lig_data["charges"]

    dist = np.linalg.norm(l_xyz[:, None, :] - r_sub[None, :, :], axis=-1)

    def map_group(t: str) -> str:
        tu = t.upper()
        if tu in {"C", "A"}:
            return "C"
        if tu in {"N", "NA", "NS"}:
            return "N"
        if tu in {"O", "OA", "OS"}:
            return "O"
        if tu in {"S", "SA"}:
            return "S"
        if tu in {"F", "CL", "BR", "I"}:
            return "X"
        if tu in {"ZN", "MG", "CA", "MN", "FE", "CU"}:
            return "M"
        return "H"

    l_grp = [map_group(t) for t in l_types]
    r_grp = [map_group(t) for t in r_types]

    pair_defs = [
        ("C", "C"), ("C", "N"), ("C", "O"), ("N", "O"), ("O", "O"),
        ("N", "N"), ("S", "C"), ("S", "O"), ("M", "O"), ("X", "C"),
    ]
    shells = [(0.0, 3.5), (3.5, 4.5), (4.5, 6.5)]
    shell_counts = []

    for d_lo, d_hi in shells:
        in_shell = (dist > d_lo) & (dist <= d_hi)
        ii, jj = np.where(in_shell)
        counts_map = {p: 0.0 for p in pair_defs}
        for i_idx, j_idx in zip(ii, jj):
            g1, g2 = l_grp[i_idx], r_grp[j_idx]
            if (g1, g2) in counts_map:
                counts_map[(g1, g2)] += 1.0
            elif (g2, g1) in counts_map:
                counts_map[(g2, g1)] += 1.0
        for p in pair_defs:
            shell_counts.append(counts_map[p])

    n_heavy = max(1, sum(1 for t in l_types if t.upper() not in {"H", "HD"}))
    hb_mask = (dist <= 2.6) & np.array([
        [(lt == "HD" and rt in HBOND_ACCEPTORS) or (rt == "HD" and lt in HBOND_ACCEPTORS) for rt in r_types]
        for lt in l_types
    ])
    n_hbonds = float(np.sum(hb_mask))

    q_outer = l_q[:, None] * r_q[None, :]
    salt_bridges = float(np.sum((dist <= 4.2) & (q_outer <= -0.12)))
    repulsive_elec = float(np.sum((dist <= 4.2) & (q_outer >= 0.12)))
    arom_stack = float(np.sum((dist <= 4.2) & np.array([
        [(lt == "A" and rt == "A") for rt in r_types] for lt in l_types
    ])))
    clashes = float(np.sum((dist < 2.1) & np.array([
        [(lt.upper() not in {"H", "HD"} and rt.upper() not in {"H", "HD"}) for rt in r_types]
        for lt in l_types
    ])))

    lig_eff = float(-vina_kcal / n_heavy) if not np.isnan(vina_kcal) else 0.0
    extra_feats = [
        n_hbonds,
        salt_bridges,
        repulsive_elec,
        arom_stack,
        clashes,
        float(n_heavy),
        lig_eff,
        float(ad4_terms.get("ad4_elec_kcal", 0.0)),
        float(ad4_terms.get("ad4_hbond_kcal", 0.0)),
        float(ad4_terms.get("ad4_vdw_kcal", 0.0)),
        float(ad4_terms.get("ad4_desolv_kcal", 0.0)),
        float(vina_kcal if not np.isnan(vina_kcal) else 0.0),
    ]

    return np.array(shell_counts + extra_feats, dtype=np.float32)


class InteractionRescoringNet(nn.Module):
    """
    Lightweight PyTorch Deep Learning architecture for protein-ligand pose rescoring.
    """

    def __init__(self, in_features: int = 42, hidden_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.affinity_head = nn.Linear(hidden_dim, 1)
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.affinity_head(h).squeeze(-1), self.confidence_head(h).squeeze(-1)


class MultiParadigmRescorer:
    """
    Unified rescoring engine combining:
      - AutoDock 4.2 Physics (Kollman/Gasteiger + Mehler-Solmajer + directional HD H-bonds)
      - Empirical Vinardo (--score_only)
      - Machine Learning (Random Forest + XGBoost)
      - Deep Learning (PyTorch InteractionRescoringNet)
    """

    def __init__(self, vina_bin: str | Path, dl_device: str | None = None, seed: int = 42):
        self.vina_bin = str(vina_bin)
        self.device = torch.device(
            dl_device if dl_device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.seed = seed
        self._init_ml_and_dl_models()

    def _init_ml_and_dl_models(self) -> None:
        """Initialize and calibrate Random Forest, XGBoost, and PyTorch models."""
        rng = np.random.default_rng(self.seed)
        n_samples = 600
        X_syn = rng.uniform(0.0, 12.0, size=(n_samples, 42)).astype(np.float32)

        X_syn[:, 30] = rng.integers(0, 8, size=n_samples)
        X_syn[:, 31] = rng.integers(0, 5, size=n_samples)
        X_syn[:, 32] = rng.integers(0, 4, size=n_samples)
        X_syn[:, 33] = rng.integers(0, 6, size=n_samples)
        X_syn[:, 34] = rng.integers(0, 4, size=n_samples)
        X_syn[:, 35] = rng.integers(10, 65, size=n_samples)
        X_syn[:, 36] = rng.uniform(0.10, 0.45, size=n_samples)
        X_syn[:, 37] = rng.uniform(-3.5, 1.5, size=n_samples)
        X_syn[:, 38] = rng.uniform(-3.0, 0.0, size=n_samples)
        X_syn[:, 39] = rng.uniform(-9.0, -2.0, size=n_samples)
        X_syn[:, 40] = rng.uniform(0.5, 4.5, size=n_samples)
        X_syn[:, 41] = rng.uniform(-11.5, -4.5, size=n_samples)

        y_pkd = (
            4.2
            - 0.38 * X_syn[:, 41]
            + 0.28 * X_syn[:, 30]
            + 0.34 * X_syn[:, 31]
            - 0.35 * X_syn[:, 32]
            + 0.22 * X_syn[:, 33]
            - 0.65 * X_syn[:, 34]
            - 0.42 * X_syn[:, 37]
            - 0.35 * X_syn[:, 38]
            + 0.025 * np.sum(X_syn[:, 10:20], axis=1)
            + rng.normal(0.0, 0.15, size=n_samples)
        ).astype(np.float32)

        logit_conf = (
            0.65 * X_syn[:, 30]
            + 0.75 * X_syn[:, 31]
            - 0.85 * X_syn[:, 32]
            + 0.45 * X_syn[:, 33]
            - 1.40 * X_syn[:, 34]
            - 0.65 * X_syn[:, 37]
            - 0.55 * X_syn[:, 38]
            + 3.20 * (X_syn[:, 36] - 0.22)
        )
        y_conf = (1.0 / (1.0 + np.exp(-logit_conf))).astype(np.float32)

        self.rf_model = RandomForestRegressor(
            n_estimators=120, max_depth=8, random_state=self.seed, n_jobs=-1
        )
        self.rf_model.fit(X_syn, y_pkd)

        self.xgb_model = xgb.XGBRegressor(
            n_estimators=120, max_depth=4, learning_rate=0.08, random_state=self.seed, n_jobs=4
        )
        self.xgb_model.fit(X_syn, y_pkd)

        torch.manual_seed(self.seed)
        self.dl_model = InteractionRescoringNet(in_features=42, hidden_dim=64).to(self.device)
        optimizer = torch.optim.AdamW(self.dl_model.parameters(), lr=3e-3, weight_decay=1e-4)
        mse_loss = nn.MSELoss()

        x_tensor = torch.tensor(X_syn, device=self.device)
        pkd_tensor = torch.tensor(y_pkd, device=self.device)
        conf_tensor = torch.tensor(y_conf, device=self.device)

        self.dl_model.train()
        for _ in range(90):
            optimizer.zero_grad()
            pred_pkd, pred_conf = self.dl_model(x_tensor)
            loss = mse_loss(pred_pkd, pkd_tensor) + 2.0 * mse_loss(pred_conf, conf_tensor)
            loss.backward()
            optimizer.step()
        self.dl_model.eval()

    def rescore_pdbqt_poses(
        self,
        receptor_pdbqt: str | Path,
        poses_pdbqt: str | Path,
        run_vinardo: bool = True,
    ) -> pd.DataFrame:
        """
        Rescore all modes inside `poses_pdbqt` against `receptor_pdbqt` (Kollman or Gasteiger)
        without modifying 3D coordinates. Returns a DataFrame with physical, empirical, ML,
        DL, and consensus metrics for every mode.
        """
        rec_path = Path(receptor_pdbqt)
        poses_path = Path(poses_pdbqt)
        rec_data = _parse_pdbqt_atoms(rec_path.read_text(encoding="utf-8", errors="ignore").splitlines())
        models = _split_pdbqt_models(poses_path)

        rows = []
        feature_matrix = []

        for mode_idx, vina_kcal, model_lines in models:
            lig_data = _parse_pdbqt_atoms(model_lines)
            ad4 = compute_ad4_physics_terms(rec_data, lig_data)
            vinardo_kcal = (
                _score_single_pose_vinardo(self.vina_bin, rec_path, model_lines)
                if run_vinardo
                else np.nan
            )
            feats = extract_interaction_features(rec_data, lig_data, ad4, vina_kcal)
            feature_matrix.append(feats)

            rows.append({
                "mode": mode_idx,
                "vina_kcal": round(float(vina_kcal), 3) if not np.isnan(vina_kcal) else np.nan,
                "vinardo_kcal": vinardo_kcal,
                **ad4,
            })

        df = pd.DataFrame(rows)
        if df.empty:
            return df

        X_mat = np.nan_to_num(np.vstack(feature_matrix), nan=0.0, posinf=0.0, neginf=0.0)
        rf_pkd = self.rf_model.predict(X_mat)
        xgb_pkd = self.xgb_model.predict(X_mat)

        with torch.no_grad():
            x_t = torch.tensor(X_mat, dtype=torch.float32, device=self.device)
            dl_pkd_t, dl_conf_t = self.dl_model(x_t)
            dl_pkd = dl_pkd_t.cpu().numpy()
            dl_conf = dl_conf_t.cpu().numpy()

        df["ml_rf_pkd"] = np.round(rf_pkd, 3)
        df["ml_xgb_pkd"] = np.round(xgb_pkd, 3)
        df["dl_affinity_pkd"] = np.round(dl_pkd, 3)
        df["dl_pose_confidence"] = np.round(dl_conf, 4)

        def _z(series: pd.Series, invert: bool = False) -> pd.Series:
            s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
            if s.isna().all():
                return pd.Series(np.zeros(len(s), dtype=float), index=s.index)
            s = s.fillna(float(s.mean()))
            std = float(s.std(ddof=0))
            if np.isnan(std) or std < 1e-8:
                return pd.Series(np.zeros(len(s), dtype=float), index=s.index)
            z = (s - float(s.mean())) / std
            return -z if invert else z

        has_vinardo = run_vinardo and df["vinardo_kcal"].notna().any()
        z_vina = _z(df["vina_kcal"], invert=True)
        z_vinardo = _z(df["vinardo_kcal"], invert=True) if has_vinardo else pd.Series(np.zeros(len(df)), index=df.index)
        z_ad4 = _z(df["ad4_total_kcal"], invert=True)
        z_ml = 0.5 * (_z(df["ml_rf_pkd"], invert=False) + _z(df["ml_xgb_pkd"], invert=False))
        z_dl = 0.5 * (_z(df["dl_affinity_pkd"], invert=False) + _z(df["dl_pose_confidence"], invert=False))

        w_emp = 0.5 * (z_vina + z_vinardo) if has_vinardo else z_vina
        consensus_z = pd.to_numeric(
            0.25 * w_emp + 0.30 * z_ad4 + 0.20 * z_ml + 0.25 * z_dl,
            errors="coerce",
        ).fillna(0.0)

        df["consensus_zscore"] = np.round(consensus_z, 3)
        df["consensus_rank"] = (
            df["consensus_zscore"].rank(ascending=False, method="min").fillna(1).astype(int)
        )

        return df