"""Plot Figure 3d and 3e: Cross-species classification performance and weights.

Runs leak-free repeated stratified cross-validation (L2 logistic regression)
with a full-pipeline label permutation test, and exports a 3-panel vector
figure showing ROC curves, permutation null distribution, and tract weights.

Written by Junrui Zhang, 2026
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold


# =============================================================================
# Paths and Key Parameters
# =============================================================================
HUMAN_DATA_PATH = Path("path/to/human_data/Human_AFQ_Data.csv")
MACAQUE_DATA_PATH = Path("path/to/macaque_data/Macaque_AFQ_Data.csv")
OUTPUT_DIR = Path("path/to/output/Figure3de")
PRECOMPUTED_AUC_CSV: Path | None = None
CACHED_PERM_CSV: Path | None = None

# Human cohort to classify: "HZNU" or "HSPH"
HUMAN_COHORT = "HZNU"

# Classification and permutation parameters
N_SPLITS = 3
N_REPEATS = 100
CV_RANDOM_STATE = 20260313
PERM_RANDOM_STATE = 20260313
N_PERMUTATIONS = 10000
N_JOBS = max(1, (os.cpu_count() or 2) - 1)
LOGREG_C = 1.0

# Core figure settings
TOTAL_WIDTH_CM = 20.0
FIG_HEIGHT_CM = 5.8
EXPORT_INDIVIDUAL_PANELS = True
PNG_DPI = 600


# =============================================================================
# Tract Definitions and Styling Constants
# =============================================================================
CM_TO_INCH = 1.0 / 2.54
SLOT1_WIDTH_CM = 5.50
SLOT2_WIDTH_CM = 5.50
SLOT3_WIDTH_CM = 9.00
HSPH_SUBJECT_IDS = {f"sub-{n:03d}" for n in range(11, 25)}

ROC_LINE_COLOR = "#D62728"
NULL_HIST_COLOR = "#94A3B8"
NULL_KDE_COLOR = "#475569"
OBS_LINE_COLOR = "#D64F38"
WEIGHT_Y_TICK_STEP = 0.2
RASTERIZE_FOLD_DOTS = False

TRACTS = [
    "AF_L", "AF_R", "ATR_L", "ATR_R", "CST_L", "CST_R", "CC_L", "CC_R",
    "FcMa", "FcMi", "IFOF_L", "IFOF_R", "ILF_L", "ILF_R", "SLF_L", "SLF_R",
    "UNC_L", "UNC_R",
]

TRACT_COLORS = {
    "AF_L": (0.035, 0.710, 0.796), "AF_R": (0.518, 0.855, 0.898),
    "ATR_L": (0.282, 0.561, 0.765), "ATR_R": (0.641, 0.780, 0.882),
    "CST_L": (1.000, 0.431, 0.004), "CST_R": (1.000, 0.716, 0.502),
    "CC_L": (0.188, 0.627, 0.196), "CC_R": (0.594, 0.814, 0.598),
    "FcMa": (0.827, 0.153, 0.153), "FcMi": (0.604, 0.118, 0.125),
    "IFOF_L": (0.510, 0.306, 0.702), "IFOF_R": (0.755, 0.653, 0.851),
    "ILF_L": (0.541, 0.337, 0.294), "ILF_R": (0.771, 0.669, 0.647),
    "SLF_L": (0.878, 0.400, 0.725), "SLF_R": (0.939, 0.700, 0.863),
    "UNC_L": (0.671, 0.678, 0.004), "UNC_R": (0.835, 0.839, 0.502),
}

TRACT_ALIASES = {tract.casefold(): tract for tract in TRACTS}
TRACT_ALIASES.update({
    "cbd_l": "CC_L", "cbd_r": "CC_R", "fma": "FcMa", "fmi": "FcMi",
    "ifo_l": "IFOF_L", "ifo_r": "IFOF_R", "uf_l": "UNC_L", "uf_r": "UNC_R",
})


# =============================================================================
# Data Loading and Feature Matrix Construction
# =============================================================================
def select_human_cohort(df: pd.DataFrame, target_cohort: str) -> pd.DataFrame:
    """Filter human subjects for the requested cohort ("HZNU" or "HSPH")."""
    cohort = target_cohort.strip().upper()
    if cohort not in {"HZNU", "HSPH"}:
        raise ValueError(f"Unsupported HUMAN_COHORT: {target_cohort!r}. Use 'HZNU' or 'HSPH'.")

    unique_subs = set(df["subject"].unique())
    is_combined = len(unique_subs) > 18 and HSPH_SUBJECT_IDS.issubset(unique_subs)

    if is_combined:
        mask = df["subject"].isin(HSPH_SUBJECT_IDS)
        selected = df.loc[mask if cohort == "HSPH" else ~mask].copy()
    else:
        # Standalone single-cohort CSV: keep all subjects under the chosen cohort label
        selected = df.copy()

    selected["cohort"] = cohort
    print(f"[Human cohort = {cohort}] Keeping {selected['subject'].nunique()} subjects.")
    return selected


def load_auc(csv_path: Path, species: str, human_cohort: str = HUMAN_COHORT) -> pd.DataFrame:
    """Compute subject-level normalized WM-SFC AUC from long-form AFQ data."""
    frame = pd.read_csv(csv_path, encoding="utf-8-sig")
    columns = {str(col).strip().casefold(): col for col in frame.columns}
    source_names = ["subject", "tractid", "nodeid", "sfc"]
    if species == "Macaque":
        source_names = ["subject", "tract", "node", "sfc"]
    missing = set(source_names) - columns.keys()
    if missing:
        raise ValueError(f"{csv_path.name}: missing columns {sorted(missing)}")

    data = frame[[columns[name] for name in source_names]].copy()
    data.columns = ["subject", "tract_raw", "node", "sfc"]
    data["subject"] = data["subject"].astype(str).str.strip()
    subjects = sorted(data["subject"].unique())

    data["tract"] = data["tract_raw"].astype(str).str.strip().str.casefold().map(TRACT_ALIASES)
    data = data.loc[data["tract"].notna()].copy()
    for col in ("node", "sfc"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data.loc[~np.isfinite(data["sfc"]), "sfc"] = np.nan

    rows = []
    for (subject, tract), profile in data.groupby(["subject", "tract"], sort=True):
        valid = profile.dropna(subset=["sfc"]).sort_values("node")
        raw_auc = np.nan
        if len(valid) >= 2:
            x = valid["node"].to_numpy(dtype=float)
            y = valid["sfc"].to_numpy(dtype=float)
            raw_auc = float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2.0))
        rows.append({
            "subject": subject,
            "tract": tract,
            "raw_sfc_auc": raw_auc,
            "normalized_sfc_auc": raw_auc / 99.0,
        })

    index = pd.MultiIndex.from_product([subjects, TRACTS], names=["subject", "tract"])
    auc = pd.DataFrame(rows).set_index(["subject", "tract"]).reindex(index).reset_index()
    auc.insert(0, "species", species)
    if species == "Human":
        return select_human_cohort(auc, human_cohort)

    auc["cohort"] = "Macaque"
    print(f"[Macaque] Keeping {auc['subject'].nunique()} subjects.")
    return auc


def build_feature_matrix(
    human_csv: Path,
    macaque_csv: Path,
    human_cohort: str = HUMAN_COHORT,
    auc_csv: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build (n_subjects x 18) AUC matrix for selected human cohort (0) vs macaques (1)."""
    cohort = human_cohort.strip().upper()
    if cohort not in {"HZNU", "HSPH"}:
        raise ValueError(f"Unsupported HUMAN_COHORT: {human_cohort!r}. Use 'HZNU' or 'HSPH'.")

    if auc_csv is not None:
        auc = pd.read_csv(auc_csv, encoding="utf-8-sig")
        required = {"cohort", "subject", "tract", "normalized_sfc_auc"}
        missing = required - set(auc.columns)
        if missing:
            raise ValueError(f"{auc_csv.name}: missing columns {sorted(missing)}")
        auc["tract"] = auc["tract"].astype(str).str.strip().str.casefold().map(TRACT_ALIASES)
        auc = auc.loc[auc["tract"].notna()].copy()
        human_df = auc.loc[auc["cohort"].astype(str).str.upper() == cohort].copy()
        mac_df = auc.loc[auc["cohort"].astype(str).str.casefold() == "macaque"].copy()
    else:
        human_df = load_auc(human_csv, "Human", human_cohort=cohort)
        mac_df = load_auc(macaque_csv, "Macaque")

    hum_piv = human_df.pivot(
        index="subject", columns="tract", values="normalized_sfc_auc"
    ).reindex(columns=TRACTS).sort_index()
    mac_piv = mac_df.pivot(
        index="subject", columns="tract", values="normalized_sfc_auc"
    ).reindex(columns=TRACTS).sort_index()

    if hum_piv.empty or mac_piv.empty:
        raise ValueError(f"Both {cohort} human and macaque cohorts must be non-empty.")

    X = np.vstack([hum_piv.to_numpy(dtype=float), mac_piv.to_numpy(dtype=float)])
    y = np.concatenate([np.zeros(len(hum_piv), dtype=int), np.ones(len(mac_piv), dtype=int)])
    subjects = hum_piv.index.tolist() + mac_piv.index.tolist()
    print(f"[Info] {cohort} n={len(hum_piv)}, Macaque n={len(mac_piv)}, missing cells={int(np.isnan(X).sum())}")
    return X, y, subjects


# =============================================================================
# Classification and Permutation Testing
# =============================================================================
def fit_fold_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    c_val: float = LOGREG_C,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit median imputer, z-scaler, and L2 logistic regression inside a fold."""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_tr_i = np.where(np.isnan(X_tr), med, X_tr)
    X_te_i = np.where(np.isnan(X_te), med, X_te)

    mu = X_tr_i.mean(axis=0)
    sd = X_tr_i.std(axis=0, ddof=0)
    sd = np.where(sd == 0.0, 1.0, sd)
    X_tr_s = (X_tr_i - mu) / sd
    X_te_s = (X_te_i - mu) / sd

    clf = LogisticRegression(
        C=c_val, penalty="l2", class_weight="balanced", solver="liblinear", max_iter=1000
    )
    clf.fit(X_tr_s, y_tr)
    return clf.predict(X_te_s), clf.decision_function(X_te_s), clf.coef_.ravel().astype(float)


def run_observed_cv(X: np.ndarray, y: np.ndarray) -> dict:
    """Run repeated stratified CV and collect ROC, BA, and fold weights."""
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=CV_RANDOM_STATE)
    fpr_grid = np.linspace(0.0, 1.0, 201)
    n_total = N_SPLITS * N_REPEATS

    fold_bas = np.empty(n_total, dtype=float)
    fold_aucs = np.empty(n_total, dtype=float)
    fold_tprs = np.empty((n_total, fpr_grid.size), dtype=float)
    fold_abs_coefs = np.empty((n_total, X.shape[1]), dtype=float)

    for idx, (tr, te) in enumerate(rskf.split(X, y)):
        y_pred, y_score, coef = fit_fold_predict(X[tr], y[tr], X[te])
        fold_bas[idx] = balanced_accuracy_score(y[te], y_pred)
        fold_aucs[idx] = roc_auc_score(y[te], y_score)
        fpr, tpr, _ = roc_curve(y[te], y_score)
        interp_tpr = np.interp(fpr_grid, fpr, tpr)
        interp_tpr[0], interp_tpr[-1] = 0.0, 1.0
        fold_tprs[idx] = interp_tpr
        fold_abs_coefs[idx] = np.abs(coef)

    repeat_bas = fold_bas.reshape(N_REPEATS, N_SPLITS).mean(axis=1)
    repeat_aucs = fold_aucs.reshape(N_REPEATS, N_SPLITS).mean(axis=1)
    repeat_tprs = fold_tprs.reshape(N_REPEATS, N_SPLITS, fpr_grid.size).mean(axis=1)

    return {
        "fpr_grid": fpr_grid,
        "mean_tpr": repeat_tprs.mean(axis=0),
        "sd_tpr_repeat": repeat_tprs.std(axis=0, ddof=1),
        "ba_mean": float(repeat_bas.mean()),
        "ba_repeat_sd": float(repeat_bas.std(ddof=1)),
        "ba_repeat_p2_5": float(np.percentile(repeat_bas, 2.5)),
        "ba_repeat_p97_5": float(np.percentile(repeat_bas, 97.5)),
        "roc_auc_mean": float(repeat_aucs.mean()),
        "roc_auc_repeat_sd": float(repeat_aucs.std(ddof=1)),
        "fold_abs_coefs": fold_abs_coefs,
        "repeat_bas": repeat_bas,
    }


def _perm_worker(args: tuple[np.ndarray, np.ndarray, int, int]) -> np.ndarray:
    """Evaluate a chunk of full-pipeline label permutations."""
    X, y, n_chunk, seed = args
    rng = np.random.default_rng(seed)
    out = np.empty(n_chunk, dtype=float)
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=CV_RANDOM_STATE)
    for k in range(n_chunk):
        y_perm = rng.permutation(y)
        fold_scores = [
            balanced_accuracy_score(y_perm[te], fit_fold_predict(X[tr], y_perm[tr], X[te])[0])
            for tr, te in rskf.split(X, y_perm)
        ]
        out[k] = float(np.mean(fold_scores))
    return out


def run_or_load_permutations(
    X: np.ndarray,
    y: np.ndarray,
    n_perm: int,
    n_jobs: int,
    perm_csv: Path | None = None,
) -> np.ndarray:
    """Load cached permutation null values or run parallel permutations."""
    if perm_csv is not None:
        df_p = pd.read_csv(perm_csv, encoding="utf-8-sig")
        for col in ("null_balanced_accuracy", "perm_balanced_accuracy", "balanced_accuracy", "ba_null"):
            if col in df_p.columns:
                vals = pd.to_numeric(df_p[col], errors="coerce").dropna().to_numpy(dtype=float)
                print(f"[Cache] Loaded {vals.size:,} null values from {perm_csv.name}")
                return vals
        num_cols = df_p.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            raise ValueError(f"{perm_csv.name}: no numeric column found.")
        return df_p[num_cols[0]].dropna().to_numpy(dtype=float)

    print(f"[Run] Running {n_perm:,} permutations across {n_jobs} worker(s)...")
    workers = max(1, min(n_jobs, n_perm))
    base_chunk, rem = divmod(n_perm, workers)
    chunk_sizes = [base_chunk + (1 if i < rem else 0) for i in range(workers)]
    seeds = np.random.SeedSequence(PERM_RANDOM_STATE).spawn(workers)
    tasks = [(X, y, sz, int(s.generate_state(1)[0])) for sz, s in zip(chunk_sizes, seeds)]

    if workers == 1:
        parts = [_perm_worker(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_perm_worker, tasks))
    return np.concatenate(parts)


def gaussian_kde_1d(values: np.ndarray, grid: np.ndarray, bw_scale: float = 1.05) -> np.ndarray:
    """Compute 1D Gaussian KDE over grid points."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = vals.size
    if n < 2:
        return np.zeros_like(grid)
    std = float(np.std(vals, ddof=1))
    iqr = float(np.subtract(*np.percentile(vals, [75, 25])))
    sigma = min(std, iqr / 1.349) if (iqr > 0 and std > 0) else max(std, 1e-3)
    bw = max(1.06 * sigma * (n ** (-0.2)) * bw_scale, 1e-3)
    dens = np.zeros_like(grid, dtype=float)
    for start in range(0, n, 1000):
        chunk = vals[start:start + 1000]
        diffs = (grid[:, None] - chunk[None, :]) / bw
        dens += np.exp(-0.5 * diffs * diffs).sum(axis=1)
    return dens / (n * bw * np.sqrt(2.0 * np.pi))


# =============================================================================
# Plotting Functions
# =============================================================================
def apply_rcparams() -> None:
    """Set editable vector fonts and axis styling."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 7.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "axes.linewidth": 0.72,
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "xtick.minor.width": 0.52,
        "ytick.minor.width": 0.52,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def draw_panel_roc(ax: plt.Axes, obs: dict) -> None:
    """Draw mean +/- 1 SD ROC curve panel."""
    ax.set_facecolor("white")
    fpr = obs["fpr_grid"]
    mean_tpr, sd_tpr = obs["mean_tpr"], obs["sd_tpr_repeat"]

    ax.plot([0.0, 1.0], [0.0, 1.0], color="#94A3B8", linewidth=0.8, linestyle="--", zorder=1)
    ax.fill_between(
        fpr, np.clip(mean_tpr - sd_tpr, 0.0, 1.0), np.clip(mean_tpr + sd_tpr, 0.0, 1.0),
        facecolor=ROC_LINE_COLOR, edgecolor="none", alpha=0.22, zorder=2,
    )
    ax.plot(fpr, mean_tpr, color=ROC_LINE_COLOR, linewidth=1.65, zorder=3)

    annot = (
        f"ROC-AUC = {obs['roc_auc_mean']:.4f} $\\pm$ {obs['roc_auc_repeat_sd']:.4f}\n"
        f"BA = {obs['ba_mean']:.3f} $\\pm$ {obs['ba_repeat_sd']:.3f}"
    )
    ax.text(
        0.96, 0.08, annot, transform=ax.transAxes, ha="right", va="bottom",
        fontsize=6.2, color="#1E293B", linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#CBD5E1", "linewidth": 0.6, "alpha": 0.92},
        zorder=4,
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_minor_locator(MultipleLocator(0.1))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_xlabel("False positive rate", labelpad=3.5)
    ax.set_ylabel("True positive rate", labelpad=3.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.tick_params(axis="both", which="major", colors="#111111", pad=2.2)
    ax.tick_params(axis="both", which="minor", colors="#475569")


def draw_panel_null_dist(ax: plt.Axes, obs: dict, null_bas: np.ndarray) -> float:
    """Draw permutation null distribution panel for balanced accuracy."""
    ax.set_facecolor("white")
    obs_ba = obs["ba_mean"]
    k_ge = int(np.sum(null_bas >= obs_ba - 1e-12))
    p_perm = (k_ge + 1.0) / (null_bas.size + 1.0)

    bins = np.linspace(0.05, 1.00, 32)
    counts, _, _ = ax.hist(
        null_bas, bins=bins, density=True,
        facecolor=NULL_HIST_COLOR, edgecolor="white", linewidth=0.45, alpha=0.58, zorder=2,
    )
    x_grid = np.linspace(0.0, 1.0, 260)
    kde_y = gaussian_kde_1d(null_bas, x_grid)
    ax.plot(x_grid, kde_y, color=NULL_KDE_COLOR, linewidth=1.15, zorder=3)

    y_peak = max(float(np.max(counts)), float(np.max(kde_y)), 1.0)
    y_step = 1.0 if y_peak <= 6.0 else 2.0
    y_top = float(np.ceil((y_peak * 1.25) / y_step) * y_step)

    null_mean, null_sd = float(np.mean(null_bas)), float(np.std(null_bas, ddof=1))
    ax.axvline(null_mean, color="#64748B", linewidth=0.75, linestyle=":", zorder=2.5)
    ax.axvline(obs_ba, color=OBS_LINE_COLOR, linewidth=1.45, linestyle="--", zorder=4)
    ax.text(obs_ba - 0.03, y_top * 0.94, "Observed", ha="right", va="top", fontsize=6.2, fontweight="bold", color=OBS_LINE_COLOR, zorder=5)

    p_str = f"{p_perm:.4f}" if p_perm >= 0.00009 else f"{p_perm:.1e}"
    obs_txt = f"BA = {obs_ba:.3f}\nNull = {null_mean:.3f} $\\pm$ {null_sd:.3f}\n$p_{{\\mathrm{{perm}}}}$ = {p_str}"
    ax.text(
        0.04, 0.95, obs_txt, transform=ax.transAxes, ha="left", va="top",
        fontsize=5.9, color="#1E293B", linespacing=1.32,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#CBD5E1", "linewidth": 0.6, "alpha": 0.92},
        zorder=6,
    )

    ax.set_xlim(0.0, 1.06)
    ax.set_ylim(0.0, y_top)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_minor_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_locator(MultipleLocator(y_step))
    ax.yaxis.set_minor_locator(MultipleLocator(y_step / 2.0))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax.set_xlabel("Balanced accuracy", labelpad=3.5)
    ax.set_ylabel("Density", labelpad=3.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.tick_params(axis="both", which="major", colors="#111111", pad=2.2)
    ax.tick_params(axis="both", which="minor", colors="#475569")
    return p_perm


def draw_panel_weights(ax: plt.Axes, fold_abs_coefs: np.ndarray) -> list[str]:
    """Draw ranked absolute logistic regression weights across folds."""
    ax.set_facecolor("white")
    order_idx = np.argsort(-fold_abs_coefs.mean(axis=0), kind="stable")
    order_tracts = [TRACTS[i] for i in order_idx]
    rng = np.random.default_rng(2026)

    for pos, col_i in enumerate(order_idx):
        tract = TRACTS[col_i]
        vals = fold_abs_coefs[:, col_i]
        box_w = 0.46
        jitter = rng.uniform(-box_w * 0.36, box_w * 0.36, size=vals.size)

        ax.scatter(
            pos + jitter, vals, s=4.2, facecolor=TRACT_COLORS[tract],
            edgecolor="none", alpha=0.55, rasterized=RASTERIZE_FOLD_DOTS, zorder=2,
        )
        ax.boxplot(
            [vals], positions=[pos], widths=box_w, patch_artist=True,
            showfliers=False, whis=1.5,
            medianprops={"color": "#111111", "linewidth": 1.05, "solid_capstyle": "butt"},
            whiskerprops={"color": "#111111", "linewidth": 0.75},
            capprops={"color": "#111111", "linewidth": 0.75},
            boxprops={"facecolor": "none", "edgecolor": "#111111", "linewidth": 0.80},
            zorder=3,
        )

    y_max_val = float(np.nanmax(fold_abs_coefs))
    step = 0.1 if y_max_val <= 0.72 else WEIGHT_Y_TICK_STEP
    y_hi = float(np.ceil((y_max_val * 1.08) / step) * step)

    ax.set_xticks(np.arange(len(order_tracts)))
    ax.set_xticklabels(order_tracts, rotation=45, ha="right", rotation_mode="anchor", fontsize=6.4)
    ax.set_xlim(-0.65, len(order_tracts) - 0.35)
    ax.set_ylim(0.0, y_hi)
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_minor_locator(MultipleLocator(step / 2.0))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_ylabel("|Logistic regression weight|", labelpad=3.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.tick_params(axis="both", which="major", colors="#111111", pad=2.0)
    ax.tick_params(axis="both", which="minor", colors="#475569")
    return order_tracts


def plot_classification_figure(
    obs: dict,
    null_bas: np.ndarray,
    output_dir: Path,
    stem: str = "Figure3de",
) -> tuple[float, list[str]]:
    """Export combined 3-panel classification figure and optional single panels."""
    apply_rcparams()
    output_dir.mkdir(parents=True, exist_ok=True)

    bottom_cm, top_cm = 1.20, 0.50
    box_h_cm = FIG_HEIGHT_CM - bottom_cm - top_cm

    p1_left_cm, p1_w_cm = 1.05, box_h_cm
    p2_left_cm, p2_w_cm = SLOT1_WIDTH_CM + 0.90, SLOT2_WIDTH_CM - 1.25
    p3_left_cm, p3_w_cm = SLOT1_WIDTH_CM + SLOT2_WIDTH_CM + 0.95, SLOT3_WIDTH_CM - 1.20

    fig = plt.figure(figsize=(TOTAL_WIDTH_CM * CM_TO_INCH, FIG_HEIGHT_CM * CM_TO_INCH))
    fig.patch.set_facecolor("white")

    ax_roc = fig.add_axes([p1_left_cm / TOTAL_WIDTH_CM, bottom_cm / FIG_HEIGHT_CM, p1_w_cm / TOTAL_WIDTH_CM, box_h_cm / FIG_HEIGHT_CM])
    ax_null = fig.add_axes([p2_left_cm / TOTAL_WIDTH_CM, bottom_cm / FIG_HEIGHT_CM, p2_w_cm / TOTAL_WIDTH_CM, box_h_cm / FIG_HEIGHT_CM])
    ax_wt = fig.add_axes([p3_left_cm / TOTAL_WIDTH_CM, bottom_cm / FIG_HEIGHT_CM, p3_w_cm / TOTAL_WIDTH_CM, box_h_cm / FIG_HEIGHT_CM])

    draw_panel_roc(ax_roc, obs)
    p_perm = draw_panel_null_dist(ax_null, obs, null_bas)
    order_tracts = draw_panel_weights(ax_wt, obs["fold_abs_coefs"])

    for ext in ("svg", "pdf", "png"):
        save_kwargs = {"dpi": PNG_DPI} if ext == "png" else {}
        fig.savefig(output_dir / f"{stem}.{ext}", **save_kwargs)
    plt.close(fig)

    if EXPORT_INDIVIDUAL_PANELS:
        suffix = "" if stem == "Figure3de" else stem.removeprefix("Figure3de")
        specs = [
            (f"Figure3d_ROC{suffix}", SLOT1_WIDTH_CM, 1.05, p1_w_cm, lambda ax: draw_panel_roc(ax, obs)),
            (f"Figure3d_NullDist{suffix}", SLOT2_WIDTH_CM, 0.90, p2_w_cm, lambda ax: draw_panel_null_dist(ax, obs, null_bas)),
            (f"Figure3e_Weights{suffix}", SLOT3_WIDTH_CM, 0.95, p3_w_cm, lambda ax: draw_panel_weights(ax, obs["fold_abs_coefs"])),
        ]
        for p_stem, w_cm, l_cm, bw_cm, draw_fn in specs:
            fig_s = plt.figure(figsize=(w_cm * CM_TO_INCH, FIG_HEIGHT_CM * CM_TO_INCH))
            fig_s.patch.set_facecolor("white")
            ax_s = fig_s.add_axes([l_cm / w_cm, bottom_cm / FIG_HEIGHT_CM, bw_cm / w_cm, box_h_cm / FIG_HEIGHT_CM])
            draw_fn(ax_s)
            fig_s.savefig(output_dir / f"{p_stem}.svg")
            plt.close(fig_s)

    return p_perm, order_tracts


# =============================================================================
# CLI Entry Point
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Run classification and plot Figure 3d-e.")
    parser.add_argument("--human-csv", type=Path, default=HUMAN_DATA_PATH, help="Path to human AFQ CSV.")
    parser.add_argument("--macaque-csv", type=Path, default=MACAQUE_DATA_PATH, help="Path to macaque AFQ CSV.")
    parser.add_argument("--auc-csv", type=Path, default=PRECOMPUTED_AUC_CSV, help="Optional precomputed AUC CSV.")
    parser.add_argument("--perm-csv", type=Path, default=CACHED_PERM_CSV, help="Optional cached permutation CSV.")
    parser.add_argument("--cohort", choices=["HZNU", "HSPH"], default=HUMAN_COHORT, help="Human cohort to classify.")
    parser.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS, help="Number of permutations.")
    parser.add_argument("--n-jobs", type=int, default=N_JOBS, help="Number of parallel workers.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory.")
    args = parser.parse_args()

    cohort = args.cohort.upper()
    X, y, _ = build_feature_matrix(args.human_csv, args.macaque_csv, cohort, args.auc_csv)
    obs = run_observed_cv(X, y)
    null_bas = run_or_load_permutations(X, y, n_perm=args.n_permutations, n_jobs=args.n_jobs, perm_csv=args.perm_csv)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "Figure3de" if cohort == "HZNU" else "Figure3de_HSPH"

    p_perm, order_tracts = plot_classification_figure(obs, null_bas, output_dir, stem=stem)

    pd.DataFrame({"null_balanced_accuracy": null_bas}).to_csv(
        output_dir / f"{stem}_perm_null.csv", index=False, encoding="utf-8-sig"
    )
    fold_df = pd.DataFrame(obs["fold_abs_coefs"], columns=TRACTS)
    fold_df.insert(0, "fold_index", np.arange(1, len(fold_df) + 1))
    fold_df.to_csv(output_dir / f"{stem}_fold_weights.csv", index=False, encoding="utf-8-sig")

    summary_df = pd.DataFrame([{
        "cohort": f"{cohort}_vs_Macaque",
        "n_human": int(np.sum(y == 0)),
        "n_macaque": int(np.sum(y == 1)),
        "cv_scheme": f"RepeatedStratifiedKFold({N_SPLITS}x{N_REPEATS})",
        "ba_mean": obs["ba_mean"],
        "ba_repeat_sd": obs["ba_repeat_sd"],
        "ba_repeat_p2_5": obs["ba_repeat_p2_5"],
        "ba_repeat_p97_5": obs["ba_repeat_p97_5"],
        "roc_auc_mean": obs["roc_auc_mean"],
        "roc_auc_repeat_sd": obs["roc_auc_repeat_sd"],
        "n_permutations": int(null_bas.size),
        "null_ba_mean": float(np.mean(null_bas)),
        "null_ba_sd": float(np.std(null_bas, ddof=1)),
        "p_perm": p_perm,
        "top8_tracts": ", ".join(order_tracts[:8]),
    }])
    summary_df.to_csv(output_dir / f"{stem}_summary.csv", index=False, encoding="utf-8-sig")

    print(
        f"[Saved] {stem} outputs in {output_dir} | "
        f"BA = {obs['ba_mean']:.4f} +/- {obs['ba_repeat_sd']:.4f} (p_perm = {p_perm:.4f})"
    )


if __name__ == "__main__":
    main()
