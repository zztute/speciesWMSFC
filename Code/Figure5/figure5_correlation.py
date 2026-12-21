"""Plot Figure 5: Tract-wise WM-SFC vs. MWF correlations and permutation tests.

Computes subject-level along-tract Pearson correlations (and Fisher z transforms)
between WM-SFC and myelin water fraction (MWF) across 18 homologous tracts, runs
within-species sign-flip and cross-species label permutation tests, and exports
editable vector figures for Panel a (barplots) and Panel b (null distributions).

Written by Junrui Zhang, 2026
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, ttest_1samp, ttest_ind

# Use non-interactive backend for headless rendering
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator


# =============================================================================
# Paths and Key Parameters
# =============================================================================
HUMAN_DATA_PATH = Path("path/to/human_data/Human_AFQ_Data.csv")
MACAQUE_DATA_PATH = Path("path/to/macaque_data/Macaque_AFQ_Data.csv")
OUTPUT_DIR = Path("path/to/output/Figure5")

# Human cohort to analyze: "HZNU" or "HSPH"
HUMAN_COHORT = "HZNU"

# Permutation testing and candidate filtering
N_PERMUTATIONS = 10000
RANDOM_SEED = 42
PERM_ALPHA = 0.05
REQUIRE_WITHIN_SPECIES_CANDIDATE = True
WITHIN_CANDIDATE_ALPHA = 0.10

# Core figure dimensions (cm) and export formats
FIG_WIDTH_CM = 20.0
PANEL_A_HEIGHT_CM = 4.8
PANEL_B_HEIGHT_CM = 5.0
EXPORT_FORMATS = (".svg", ".pdf", ".png")
PNG_DPI = 600


# =============================================================================
# Tract Definitions and Styling Constants
# =============================================================================
CM_TO_INCH = 1.0 / 2.54
HSPH_SUBJECT_IDS = {f"sub-{n:03d}" for n in range(11, 25)}
WITHIN_ALTERNATIVE = "two-sided"

# Fixed per-dataset seed offsets for reproducible within-species permutations
DATASET_SEED_OFFSETS = {"HSPH": 0, "HZNU": 1000, "macaque": 2000}
DATASET_TITLES = {"HSPH": "Human (HSPH)", "HZNU": "Human", "macaque": "Macaque"}

BARPLOT_YTICK_MAJOR = 0.20
BARPLOT_YTICK_MINOR = 0.10
PERM_XTICK_MAJOR = 0.40
PERM_XTICK_MINOR = 0.20
PERM_YTICK_MAJOR = 0.50
PERM_YTICK_MINOR = 0.25

TRACT_ORDER = [
    "AF_L", "AF_R", "ATR_L", "ATR_R", "CC_L", "CC_R", "CST_L", "CST_R", "FcMi",
    "IFOF_L", "IFOF_R", "ILF_L", "ILF_R", "SLF_L", "SLF_R", "UNC_L", "UNC_R", "FcMa",
]

TRACT_COLORS = {
    "AF_L": (0.035, 0.710, 0.796), "AF_R": (0.518, 0.855, 0.898),
    "ATR_L": (0.282, 0.561, 0.765), "ATR_R": (0.641, 0.780, 0.882),
    "CC_L": (0.188, 0.627, 0.196), "CC_R": (0.594, 0.814, 0.598),
    "CST_L": (1.000, 0.431, 0.004), "CST_R": (1.000, 0.716, 0.502),
    "IFOF_L": (0.510, 0.306, 0.702), "IFOF_R": (0.755, 0.653, 0.851),
    "ILF_L": (0.541, 0.337, 0.294), "ILF_R": (0.771, 0.669, 0.647),
    "SLF_L": (0.878, 0.400, 0.725), "SLF_R": (0.939, 0.700, 0.863),
    "UNC_L": (0.671, 0.678, 0.004), "UNC_R": (0.835, 0.839, 0.502),
    "FcMi": (0.604, 0.118, 0.125), "FcMa": (0.827, 0.153, 0.153),
}

TRACT_ALIASES = {t.casefold(): t for t in TRACT_ORDER}
TRACT_ALIASES.update({
    "forceps major": "FcMa", "forceps minor": "FcMi",
    "left arcuate": "AF_L", "right arcuate": "AF_R",
    "left anterior thalamic": "ATR_L", "right anterior thalamic": "ATR_R",
    "left cingulum cingulate": "CC_L", "right cingulum cingulate": "CC_R",
    "left corticospinal": "CST_L", "right corticospinal": "CST_R",
    "left inferior fronto-occipital": "IFOF_L", "right inferior fronto-occipital": "IFOF_R",
    "left inferior longitudinal": "ILF_L", "right inferior longitudinal": "ILF_R",
    "left superior longitudinal": "SLF_L", "right superior longitudinal": "SLF_R",
    "left uncinate": "UNC_L", "right uncinate": "UNC_R",
    "cbd_l": "CC_L", "cbd_r": "CC_R",
    "ifo_l": "IFOF_L", "ifo_r": "IFOF_R",
    "uf_l": "UNC_L", "uf_r": "UNC_R",
    "fmi": "FcMi", "fma": "FcMa",
})


# =============================================================================
# Data Loading and Preprocessing
# =============================================================================
def read_csv_robust(csv_path: Path) -> pd.DataFrame:
    """Read CSV using common text encodings."""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "latin1"):
        try:
            return pd.read_csv(csv_path, encoding=encoding)
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Unable to read CSV: {csv_path}; error={last_error}")


def normalize_key(text: str) -> str:
    """Strip non-alphanumeric characters for column matching."""
    return re.sub(r"[^a-z0-9]+", "", str(text).strip().lower())


def detect_column(df: pd.DataFrame, candidates: list[str], context: str) -> str:
    """Match the first available column name from candidates."""
    lookup = {normalize_key(col): col for col in df.columns}
    for candidate in candidates:
        key = normalize_key(candidate)
        if key in lookup:
            return lookup[key]
    raise ValueError(f"[{context}] Missing column; expected one of {candidates}, got {list(df.columns)}")


def normalize_tract_name(raw_name: object) -> str | None:
    """Map raw tract label to harmonized tract ID."""
    if pd.isna(raw_name):
        return None
    name = str(raw_name).strip()
    return TRACT_ALIASES.get(name.casefold()) if name else None


def to_one_based_nodes(nodes: pd.Series) -> pd.Series:
    """Convert 0-based node indices (0..99) to 1-based (1..100)."""
    nodes = pd.to_numeric(nodes, errors="coerce")
    if nodes.notna().any() and float(nodes.min()) == 0.0 and float(nodes.max()) <= 99.0:
        nodes = nodes + 1
    return nodes


def select_human_cohort(df: pd.DataFrame, target_cohort: str) -> pd.DataFrame:
    """Filter human subjects for the requested cohort ("HZNU" or "HSPH")."""
    cohort = target_cohort.strip().upper()
    if cohort not in {"HZNU", "HSPH"}:
        raise ValueError(f"Unsupported HUMAN_COHORT: {target_cohort!r}. Use 'HZNU' or 'HSPH'.")

    unique_subs = set(df["Subject"].unique())
    is_combined = len(unique_subs) > 18 and HSPH_SUBJECT_IDS.issubset(unique_subs)

    if is_combined:
        mask = df["Subject"].isin(HSPH_SUBJECT_IDS)
        selected = df.loc[mask if cohort == "HSPH" else ~mask].copy()
    else:
        # Standalone single-cohort CSV: keep all subjects
        selected = df.copy()

    selected["Dataset"] = cohort
    print(f"[Human cohort = {cohort}] Keeping {selected['Subject'].nunique()} subjects.")
    return selected


def load_species_data(
    csv_path: Path, species: str, human_cohort: str = HUMAN_COHORT
) -> pd.DataFrame:
    """Load along-tract SFC and MWF profiles for one species."""
    df = read_csv_robust(csv_path)
    context = f"{species} AFQ"

    subject_col = detect_column(df, ["Subject", "subject", "subj"], context)
    tract_col = detect_column(df, ["tractID", "Tract", "tract", "bundle"], context)
    node_col = detect_column(df, ["nodeID", "Node", "node"], context)
    sfc_col = detect_column(df, ["sfc", "SFC"], context)
    mwf_col = detect_column(df, ["MWF", "MWI"], context)

    out = pd.DataFrame({
        "Dataset": "macaque",
        "Subject": df[subject_col].astype(str).str.strip(),
        "Tract": df[tract_col].map(normalize_tract_name),
        "Node": to_one_based_nodes(df[node_col]),
        "SFC": pd.to_numeric(df[sfc_col], errors="coerce"),
        "MWF": pd.to_numeric(df[mwf_col], errors="coerce"),
    })
    out = out[out["Tract"].isin(TRACT_ORDER)].dropna(subset=["Node"]).copy()
    out["Node"] = out["Node"].astype(int)

    if species == "Human":
        out = select_human_cohort(out, human_cohort)
    else:
        print(f"[Macaque] Keeping {out['Subject'].nunique()} subjects.")

    return out.sort_values(["Dataset", "Subject", "Tract", "Node"]).reset_index(drop=True)


# =============================================================================
# Correlation and Permutation Statistics
# =============================================================================
def safe_pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson r after removing non-finite pairs."""
    valid = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[valid], y[valid]
    if xv.size < 3 or np.isclose(np.std(xv, ddof=0), 0.0) or np.isclose(np.std(yv, ddof=0), 0.0):
        return np.nan
    return float(pearsonr(xv, yv)[0])


def fisher_r_to_z(r_value: float, clip_value: float = 0.999999) -> float:
    """Apply Fisher r-to-z transformation."""
    if not np.isfinite(r_value):
        return np.nan
    return float(np.arctanh(float(np.clip(r_value, -clip_value, clip_value))))


def fdr_bh(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted p-values."""
    arr = np.asarray(p_values, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return out.tolist()

    finite = arr[finite_mask]
    order = np.argsort(finite)
    ranked = finite[order]
    n = ranked.size
    adjusted = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    restored = np.empty(n, dtype=float)
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    out[finite_mask] = restored
    return out.tolist()


def p_to_stars(p_value: float) -> str:
    """Format FDR-corrected p-value as stars."""
    if not np.isfinite(p_value):
        return "NA"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def p_to_plot_marker(p_value: float) -> str:
    """Format uncorrected p-value for barplot/histogram annotations."""
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    if p_value < 0.10:
        return "\u2020"
    return ""


def compute_subject_correlations(df: pd.DataFrame, dataset_order: list[str]) -> pd.DataFrame:
    """Compute subject-level along-tract SFC-MWF Pearson r and Fisher z."""
    rows: list[dict[str, object]] = []
    for (dataset, subject, tract), tract_df in df.groupby(["Dataset", "Subject", "Tract"], sort=True, observed=True):
        pair_df = (
            tract_df[["Node", "SFC", "MWF"]]
            .dropna(subset=["SFC", "MWF"])
            .groupby("Node", as_index=False)[["SFC", "MWF"]]
            .mean()
            .sort_values("Node")
        )
        r_val = safe_pearson_r(pair_df["SFC"].to_numpy(float), pair_df["MWF"].to_numpy(float))
        rows.append({
            "Dataset": dataset,
            "Subject": subject,
            "Tract": tract,
            "pearson_r": r_val,
            "fisher_z": fisher_r_to_z(r_val),
            "n_valid_nodes": int(pair_df.shape[0]),
        })

    corr_df = pd.DataFrame(rows)
    corr_df["Dataset"] = pd.Categorical(corr_df["Dataset"], categories=dataset_order, ordered=True)
    corr_df["Tract"] = pd.Categorical(corr_df["Tract"], categories=TRACT_ORDER, ordered=True)
    return corr_df.sort_values(["Dataset", "Tract", "Subject"]).reset_index(drop=True)


def summarize_by_tract(corr_df: pd.DataFrame, dataset_order: list[str]) -> pd.DataFrame:
    """Summarize mean, SD, and SEM of Pearson r and Fisher z per dataset and tract."""
    rows: list[dict[str, object]] = []
    for (dataset, tract), tract_df in corr_df.groupby(["Dataset", "Tract"], observed=False, sort=True):
        r_vals = tract_df["pearson_r"].to_numpy(dtype=float)
        z_vals = tract_df["fisher_z"].to_numpy(dtype=float)
        r_vals, z_vals = r_vals[np.isfinite(r_vals)], z_vals[np.isfinite(z_vals)]
        rows.append({
            "Dataset": dataset,
            "Tract": tract,
            "n_subjects": int(z_vals.size),
            "mean_r": float(np.mean(r_vals)) if r_vals.size else np.nan,
            "std_r": float(np.std(r_vals, ddof=1)) if r_vals.size > 1 else np.nan,
            "sem_r": float(np.std(r_vals, ddof=1) / np.sqrt(r_vals.size)) if r_vals.size > 1 else np.nan,
            "mean_z": float(np.mean(z_vals)) if z_vals.size else np.nan,
            "std_z": float(np.std(z_vals, ddof=1)) if z_vals.size > 1 else np.nan,
            "sem_z": float(np.std(z_vals, ddof=1) / np.sqrt(z_vals.size)) if z_vals.size > 1 else np.nan,
        })

    summary = pd.DataFrame(rows)
    summary["Dataset"] = pd.Categorical(summary["Dataset"], categories=dataset_order, ordered=True)
    summary["Tract"] = pd.Categorical(summary["Tract"], categories=TRACT_ORDER, ordered=True)
    return summary.sort_values(["Dataset", "Tract"]).reset_index(drop=True)


def sign_flip_test_against_zero(
    sample: np.ndarray, n_permutations: int, seed: int, alternative: str = "two-sided"
) -> tuple[float, float]:
    """Run one-sample sign-flip permutation test against zero."""
    vals = sample[np.isfinite(sample)]
    if vals.size < 2:
        return np.nan, np.nan
    obs_mean = float(np.mean(vals))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, vals.size), replace=True)
    null_dist = (signs * vals[None, :]).mean(axis=1)
    if alternative == "two-sided":
        p_val = float((1 + np.sum(np.abs(null_dist) >= abs(obs_mean))) / (n_permutations + 1))
    elif alternative == "greater":
        p_val = float((1 + np.sum(null_dist >= obs_mean)) / (n_permutations + 1))
    else:
        p_val = float((1 + np.sum(null_dist <= obs_mean)) / (n_permutations + 1))
    return obs_mean, p_val


def test_within_species(
    corr_df: pd.DataFrame,
    dataset_order: list[str],
    n_permutations: int,
    random_seed: int,
) -> pd.DataFrame:
    """Test tract-wise Fisher z against zero within each species."""
    rows: list[dict[str, object]] = []
    for dataset in dataset_order:
        ds_df = corr_df[corr_df["Dataset"] == dataset]
        offset = DATASET_SEED_OFFSETS.get(dataset, 0)
        for tract_idx, tract in enumerate(TRACT_ORDER):
            vals = ds_df.loc[ds_df["Tract"] == tract, "fisher_z"].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            seed = int(random_seed + offset + tract_idx)

            t_stat, p_ttest = (np.nan, np.nan)
            if vals.size >= 2:
                t_stat, p_ttest = ttest_1samp(vals, popmean=0.0, nan_policy="omit")
            obs_mean, p_perm = sign_flip_test_against_zero(vals, n_permutations, seed, WITHIN_ALTERNATIVE)

            rows.append({
                "Dataset": dataset,
                "Tract": tract,
                "n_subjects": int(vals.size),
                "mean_z": float(np.mean(vals)) if vals.size else np.nan,
                "std_z": float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan,
                "sem_z": float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else np.nan,
                "t_statistic_one_sample": float(t_stat) if np.isfinite(t_stat) else np.nan,
                "p_value_raw_ttest": float(p_ttest) if np.isfinite(p_ttest) else np.nan,
                "permutation_observed_mean": float(obs_mean) if np.isfinite(obs_mean) else np.nan,
                "p_value_raw_permutation": float(p_perm) if np.isfinite(p_perm) else np.nan,
            })

    stats_df = pd.DataFrame(rows)
    for dataset in dataset_order:
        mask = stats_df["Dataset"] == dataset
        stats_df.loc[mask, "p_value_fdr_ttest"] = fdr_bh(stats_df.loc[mask, "p_value_raw_ttest"].tolist())
        stats_df.loc[mask, "p_value_fdr_permutation"] = fdr_bh(stats_df.loc[mask, "p_value_raw_permutation"].tolist())

    stats_df["significance_raw_permutation"] = stats_df["p_value_raw_permutation"].apply(p_to_plot_marker)
    stats_df["significance_fdr_permutation"] = stats_df["p_value_fdr_permutation"].apply(p_to_stars)
    stats_df["Dataset"] = pd.Categorical(stats_df["Dataset"], categories=dataset_order, ordered=True)
    stats_df["Tract"] = pd.Categorical(stats_df["Tract"], categories=TRACT_ORDER, ordered=True)
    return stats_df.sort_values(["Dataset", "Tract"]).reset_index(drop=True)


def permutation_mean_diff_test(
    sample_a: np.ndarray, sample_b: np.ndarray, n_permutations: int, seed: int
) -> tuple[float, float, np.ndarray]:
    """Run two-sided label permutation test on mean difference (a - b)."""
    a = sample_a[np.isfinite(sample_a)]
    b = sample_b[np.isfinite(sample_b)]
    if a.size < 2 or b.size < 2:
        return np.nan, np.nan, np.full(n_permutations, np.nan, dtype=float)

    obs_diff = float(np.mean(a) - np.mean(b))
    pooled = np.concatenate([a, b])
    n_a = a.size
    rng = np.random.default_rng(seed)

    null_dist = np.empty(n_permutations, dtype=float)
    for k in range(n_permutations):
        perm = rng.permutation(pooled)
        null_dist[k] = float(np.mean(perm[:n_a]) - np.mean(perm[n_a:]))

    p_val = float((1 + np.sum(np.abs(null_dist) >= abs(obs_diff))) / (n_permutations + 1))
    return obs_diff, p_val, null_dist


def compare_cross_species(
    corr_df: pd.DataFrame,
    dataset_a: str,
    dataset_b: str,
    n_permutations: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare tract-wise Fisher z between human cohort and macaques."""
    rows: list[dict[str, object]] = []
    null_rows: list[dict[str, object]] = []

    for tract_idx, tract in enumerate(TRACT_ORDER):
        t_df = corr_df[corr_df["Tract"] == tract]
        vals_a = t_df.loc[t_df["Dataset"] == dataset_a, "fisher_z"].to_numpy(dtype=float)
        vals_b = t_df.loc[t_df["Dataset"] == dataset_b, "fisher_z"].to_numpy(dtype=float)
        vals_a, vals_b = vals_a[np.isfinite(vals_a)], vals_b[np.isfinite(vals_b)]

        t_welch, p_welch = (np.nan, np.nan)
        u_stat, p_mwu = (np.nan, np.nan)
        if vals_a.size >= 2 and vals_b.size >= 2:
            t_welch, p_welch = ttest_ind(vals_a, vals_b, equal_var=False, nan_policy="omit")
            u_stat, p_mwu = mannwhitneyu(vals_a, vals_b, alternative="two-sided", method="auto")

        seed = int(random_seed + tract_idx)
        obs_diff, p_perm, null_dist = permutation_mean_diff_test(vals_a, vals_b, n_permutations, seed)

        rows.append({
            "Dataset_A": dataset_a,
            "Dataset_B": dataset_b,
            "Tract": tract,
            "n_human": int(vals_a.size),
            "n_macaque": int(vals_b.size),
            "mean_z_human": float(np.mean(vals_a)) if vals_a.size else np.nan,
            "mean_z_macaque": float(np.mean(vals_b)) if vals_b.size else np.nan,
            "permutation_observed_mean_diff": float(obs_diff) if np.isfinite(obs_diff) else np.nan,
            "t_statistic_welch": float(t_welch) if np.isfinite(t_welch) else np.nan,
            "p_value_raw_ttest": float(p_welch) if np.isfinite(p_welch) else np.nan,
            "u_statistic": float(u_stat) if np.isfinite(u_stat) else np.nan,
            "p_value_raw_mannwhitney": float(p_mwu) if np.isfinite(p_mwu) else np.nan,
            "p_value_raw_permutation": float(p_perm) if np.isfinite(p_perm) else np.nan,
        })
        null_rows.extend({
            "Dataset_A": dataset_a,
            "Dataset_B": dataset_b,
            "Tract": tract,
            "permutation_index": idx + 1,
            "permuted_mean_diff": float(val) if np.isfinite(val) else np.nan,
            "observed_mean_diff": float(obs_diff) if np.isfinite(obs_diff) else np.nan,
        } for idx, val in enumerate(null_dist))

    stats_df = pd.DataFrame(rows)
    stats_df["p_value_fdr_ttest"] = fdr_bh(stats_df["p_value_raw_ttest"].tolist())
    stats_df["p_value_fdr_mannwhitney"] = fdr_bh(stats_df["p_value_raw_mannwhitney"].tolist())
    stats_df["p_value_fdr_permutation"] = fdr_bh(stats_df["p_value_raw_permutation"].tolist())
    stats_df["significance_raw_permutation"] = stats_df["p_value_raw_permutation"].apply(p_to_plot_marker)
    stats_df["significance_fdr_permutation"] = stats_df["p_value_fdr_permutation"].apply(p_to_stars)
    stats_df["Tract"] = pd.Categorical(stats_df["Tract"], categories=TRACT_ORDER, ordered=True)
    return stats_df.sort_values("Tract").reset_index(drop=True), pd.DataFrame(null_rows)


# =============================================================================
# Plotting Functions
# =============================================================================
def apply_rcparams() -> None:
    """Set editable Arial vector fonts and axis styling."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.4,
        "axes.linewidth": 0.60,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "xtick.major.width": 0.60,
        "ytick.major.width": 0.60,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.minor.width": 0.50,
        "ytick.minor.width": 0.50,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def enforce_svg_arial_font(svg_path: Path) -> None:
    """Normalize generic SVG font families to explicit Arial."""
    txt = svg_path.read_text(encoding="utf-8")
    txt = txt.replace("'sans-serif'", "'Arial'").replace("'DejaVu Sans'", "'Arial'")
    svg_path.write_text(txt, encoding="utf-8")


def save_figure(fig: plt.Figure, output_base: Path) -> None:
    """Export figure at exact physical canvas dimensions in configured formats."""
    output_base.parent.mkdir(parents=True, exist_ok=True)
    for suffix in EXPORT_FORMATS:
        target = output_base.with_suffix(suffix)
        save_kwargs = {"dpi": PNG_DPI} if suffix.lower() == ".png" else {}
        fig.savefig(target, **save_kwargs)
        if suffix.lower() == ".svg":
            enforce_svg_arial_font(target)
    plt.close(fig)


def compute_independent_ylim(dataset_df: pd.DataFrame) -> tuple[float, float, float]:
    """Compute species-specific y-axis limits snapped to minor ticks."""
    means = dataset_df["mean_r"].to_numpy(dtype=float)
    sems = dataset_df["sem_r"].fillna(0.0).to_numpy(dtype=float)
    y_max = float(np.nanmax(np.concatenate([means + sems, means])))
    y_min = float(np.nanmin(np.concatenate([means - sems, means])))
    if not np.isfinite(y_max):
        y_max = 0.3
    if not np.isfinite(y_min):
        y_min = -0.3

    span = max(y_max - y_min, 0.2)
    marker_offset = max(span * 0.035, 0.014)

    has_bot_sig = has_top_sig = False
    for _, row in dataset_df.iterrows():
        lbl = str(row.get("significance_raw_permutation", "")).strip()
        if lbl and lbl.lower() != "nan":
            m = float(row["mean_r"])
            s = float(row["sem_r"]) if np.isfinite(row["sem_r"]) else 0.0
            if m < 0 and (m - s) <= y_min + 0.08 * span:
                has_bot_sig = True
            if m >= 0 and (m + s) >= y_max - 0.08 * span:
                has_top_sig = True

    pad_bot = marker_offset * (3.8 if has_bot_sig else 1.5)
    pad_top = marker_offset * (4.0 if has_top_sig else 1.8)
    y_lo = float(np.floor((y_min - pad_bot) / BARPLOT_YTICK_MINOR) * BARPLOT_YTICK_MINOR)
    y_hi = float(np.ceil((y_max + pad_top) / BARPLOT_YTICK_MINOR) * BARPLOT_YTICK_MINOR)
    return y_lo, y_hi, marker_offset


def plot_panel_a_barplots(
    plot_df: pd.DataFrame, dataset_order: list[str], output_base: Path
) -> None:
    """Plot Figure 5a side-by-side tract barplots with independent y-axes."""
    fig, axes = plt.subplots(
        1, len(dataset_order),
        figsize=(FIG_WIDTH_CM * CM_TO_INCH, PANEL_A_HEIGHT_CM * CM_TO_INCH),
        sharey=False,
    )
    fig.patch.set_facecolor("white")
    axes = np.atleast_1d(axes)
    bar_width = (2.0 / 3.0) * 0.8

    for ax, dataset in zip(axes, dataset_order):
        ds_df = plot_df[plot_df["Dataset"] == dataset].copy()
        x = np.arange(ds_df.shape[0], dtype=float)
        means = ds_df["mean_r"].to_numpy(dtype=float)
        sems = ds_df["sem_r"].to_numpy(dtype=float)
        colors = [TRACT_COLORS.get(t, (0.5, 0.5, 0.5)) for t in ds_df["Tract"].astype(str)]

        y_lo, y_hi, marker_offset = compute_independent_ylim(ds_df)

        ax.bar(
            x, means, yerr=sems, width=bar_width, color=colors, edgecolor="none",
            capsize=1.4, error_kw={"elinewidth": 0.65, "capsize": 1.4, "capthick": 0.65, "ecolor": "#333333"},
        )

        for idx, row in ds_df.reset_index(drop=True).iterrows():
            label = str(row.get("significance_raw_permutation", "")).strip()
            if not label or label.lower() == "nan":
                continue
            mean_val = float(row["mean_r"])
            sem_val = float(row["sem_r"]) if np.isfinite(row["sem_r"]) else 0.0
            y_pos = mean_val + sem_val + marker_offset if mean_val >= 0 else mean_val - sem_val - marker_offset
            va = "bottom" if mean_val >= 0 else "top"
            ax.text(x[idx], y_pos, label, ha="center", va=va, fontsize=7.4, color="#222222")

        ax.axhline(0.0, color="#808080", linewidth=0.60, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(ds_df["Tract"].astype(str), rotation=45, ha="right", rotation_mode="anchor", fontsize=6.2)
        ax.set_xlabel("Tract", fontsize=7.2, labelpad=2.0)
        ax.set_ylabel("Mean Pearson r", fontsize=7.2, labelpad=2.5)
        ax.set_title(DATASET_TITLES.get(dataset, dataset), fontsize=8.2, fontweight="bold", pad=3.5)
        ax.set_ylim(y_lo, y_hi)

        ax.yaxis.set_major_locator(MultipleLocator(BARPLOT_YTICK_MAJOR))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.yaxis.set_minor_locator(MultipleLocator(BARPLOT_YTICK_MINOR))
        ax.tick_params(axis="y", which="major", labelsize=6.2, pad=1.8)
        ax.tick_params(axis="x", which="major", pad=1.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.068, right=0.988, top=0.885, bottom=0.255, wspace=0.185)
    save_figure(fig, output_base)


def select_candidate_tracts(
    compare_df: pd.DataFrame,
    within_df: pd.DataFrame,
    dataset_a: str,
    dataset_b: str,
) -> list[str]:
    """Select tracts with cross-species p < PERM_ALPHA and optional within-species filter."""
    p_cross = pd.to_numeric(compare_df["p_value_raw_permutation"], errors="coerce")
    mask = np.isfinite(p_cross) & (p_cross < PERM_ALPHA)

    if REQUIRE_WITHIN_SPECIES_CANDIDATE:
        w_a = within_df.loc[within_df["Dataset"] == dataset_a].set_index("Tract")["p_value_raw_permutation"]
        w_b = within_df.loc[within_df["Dataset"] == dataset_b].set_index("Tract")["p_value_raw_permutation"]
        p_a = compare_df["Tract"].astype(str).map(w_a).to_numpy(dtype=float)
        p_b = compare_df["Tract"].astype(str).map(w_b).to_numpy(dtype=float)
        within_ok = (np.isfinite(p_a) & (p_a < WITHIN_CANDIDATE_ALPHA)) | (
            np.isfinite(p_b) & (p_b < WITHIN_CANDIDATE_ALPHA)
        )
        mask &= within_ok

    sub = compare_df.loc[mask, ["Tract"]].copy()
    sub["Tract"] = pd.Categorical(sub["Tract"].astype(str), categories=TRACT_ORDER, ordered=True)
    return sub.sort_values("Tract")["Tract"].astype(str).tolist()


def plot_panel_b_permutations(
    compare_df: pd.DataFrame,
    null_df: pd.DataFrame,
    within_df: pd.DataFrame,
    dataset_a: str,
    dataset_b: str,
    output_base: Path,
) -> list[str]:
    """Plot Figure 5b permutation null distributions in a single horizontal row."""
    selected = select_candidate_tracts(compare_df, within_df, dataset_a, dataset_b)
    if not selected:
        print(f"[Warning] No candidate tracts matched p < {PERM_ALPHA:g}; skipping Panel b.")
        return []

    fig, axes = plt.subplots(
        1, len(selected),
        figsize=(FIG_WIDTH_CM * CM_TO_INCH, PANEL_B_HEIGHT_CM * CM_TO_INCH),
        sharey=False,
    )
    fig.patch.set_facecolor("white")
    axes = np.atleast_1d(axes).flatten()

    x_min, x_max = np.inf, -np.inf
    for tract in selected:
        t_null = null_df.loc[null_df["Tract"].astype(str) == tract, "permuted_mean_diff"].to_numpy(dtype=float)
        t_null = t_null[np.isfinite(t_null)]
        obs = float(compare_df.loc[compare_df["Tract"].astype(str) == tract, "permutation_observed_mean_diff"].iloc[0])
        if t_null.size:
            x_min = min(x_min, float(t_null.min()), obs)
            x_max = max(x_max, float(t_null.max()), obs)

    if not np.isfinite(x_min) or not np.isfinite(x_max):
        x_min, x_max = -1.0, 1.0
    pad = max((x_max - x_min) * 0.04, 0.03)
    x_lo = float(np.floor((x_min - pad) / PERM_XTICK_MINOR) * PERM_XTICK_MINOR)
    x_hi = float(np.ceil((x_max + pad) / PERM_XTICK_MINOR) * PERM_XTICK_MINOR)

    for idx, (ax, tract) in enumerate(zip(axes, selected)):
        row = compare_df.loc[compare_df["Tract"].astype(str) == tract].iloc[0]
        color = TRACT_COLORS.get(tract, (0.5, 0.5, 0.5))
        obs = float(row["permutation_observed_mean_diff"])
        p_val = float(row["p_value_raw_permutation"])
        sig = str(row.get("significance_raw_permutation", "")).strip()
        if sig.lower() == "nan":
            sig = ""

        null_vals = null_df.loc[null_df["Tract"].astype(str) == tract, "permuted_mean_diff"].to_numpy(dtype=float)
        null_vals = null_vals[np.isfinite(null_vals)]

        counts, _, _ = ax.hist(null_vals, bins=32, density=True, color=(0.65, 0.65, 0.65, 0.52), edgecolor="none")
        ax.axvline(obs, color=color, linewidth=1.6)

        obs_frac = (obs - x_lo) / max(x_hi - x_lo, 1e-6)
        ann_x, ann_ha = (0.97, "right") if obs_frac < 0.45 else (0.03, "left")
        ann_txt = f"obs = {obs:.3f}\np = {p_val:.4g}" + (f"\n{sig}" if sig else "")
        ax.text(ann_x, 0.97, ann_txt, transform=ax.transAxes, ha=ann_ha, va="top", fontsize=6.2, color="#222222", linespacing=1.25)

        ax.set_title(tract, fontsize=8.0, fontweight="bold", pad=4.0)
        ax.set_xlim(x_lo, x_hi)
        ax.xaxis.set_major_locator(MultipleLocator(PERM_XTICK_MAJOR))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.xaxis.set_minor_locator(MultipleLocator(PERM_XTICK_MINOR))
        ax.tick_params(axis="x", which="major", labelsize=6.2, pad=2.0)

        peak = float(np.nanmax(counts)) if counts.size else 1.5
        y_top = float(np.ceil((peak * 1.22) / PERM_YTICK_MINOR) * PERM_YTICK_MINOR)
        ax.set_ylim(0.0, y_top)
        ax.yaxis.set_major_locator(MultipleLocator(PERM_YTICK_MAJOR))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.yaxis.set_minor_locator(MultipleLocator(PERM_YTICK_MINOR))
        ax.tick_params(axis="y", which="major", labelsize=6.2, pad=2.0)

        if idx == 0:
            ax.set_ylabel("Density", fontsize=7.4, labelpad=3.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    a_title = DATASET_TITLES.get(dataset_a, dataset_a)
    b_title = DATASET_TITLES.get(dataset_b, dataset_b)
    fig.supxlabel(f"Permuted mean difference in Fisher z ({a_title} - {b_title})", fontsize=7.4, y=0.035)
    fig.subplots_adjust(left=0.056, right=0.986, top=0.875, bottom=0.220, wspace=0.22)
    save_figure(fig, output_base)
    return selected


# =============================================================================
# CLI Entry Point
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Compute SFC-MWF correlations and plot Figure 5.")
    parser.add_argument("--human-csv", type=Path, default=HUMAN_DATA_PATH, help="Path to human AFQ CSV.")
    parser.add_argument("--macaque-csv", type=Path, default=MACAQUE_DATA_PATH, help="Path to macaque AFQ CSV.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--cohort", choices=["HZNU", "HSPH"], default=HUMAN_COHORT, help="Human cohort to analyze.")
    parser.add_argument("--n-perm", type=int, default=N_PERMUTATIONS, help="Number of permutations.")
    args = parser.parse_args()

    apply_rcparams()
    cohort = args.cohort.upper()
    dataset_order = [cohort, "macaque"]
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    human_df = load_species_data(args.human_csv, "Human", human_cohort=cohort)
    macaque_df = load_species_data(args.macaque_csv, "Macaque")
    all_df = pd.concat([human_df, macaque_df], ignore_index=True)

    corr_df = compute_subject_correlations(all_df, dataset_order)
    summary_df = summarize_by_tract(corr_df, dataset_order)
    within_df = test_within_species(corr_df, dataset_order, args.n_perm, RANDOM_SEED)
    compare_df, null_df = compare_cross_species(corr_df, cohort, "macaque", args.n_perm, RANDOM_SEED)

    plot_df = summary_df.merge(
        within_df[["Dataset", "Tract", "p_value_raw_permutation", "significance_raw_permutation"]],
        on=["Dataset", "Tract"],
        how="left",
    )

    stem_tag = "" if cohort == "HZNU" else f"_{cohort}"
    corr_df.to_csv(out_dir / f"Figure5_subject_correlations{stem_tag}.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(out_dir / f"Figure5_tract_summary{stem_tag}.csv", index=False, encoding="utf-8-sig")
    within_df.to_csv(out_dir / f"Figure5_within_species_stats{stem_tag}.csv", index=False, encoding="utf-8-sig")
    compare_df.to_csv(out_dir / f"Figure5_cross_species_stats{stem_tag}.csv", index=False, encoding="utf-8-sig")
    null_df.to_csv(out_dir / f"Figure5_cross_species_perm_null{stem_tag}.csv", index=False, encoding="utf-8-sig")

    fig5a_base = out_dir / f"Figure5a_sfc_mwf_barplot{stem_tag}"
    fig5b_base = out_dir / f"Figure5b_permutation_null{stem_tag}"
    plot_panel_a_barplots(plot_df, dataset_order, fig5a_base)
    selected = plot_panel_b_permutations(compare_df, null_df, within_df, cohort, "macaque", fig5b_base)

    print(f"[Saved] Figure 5a ({FIG_WIDTH_CM:.1f} x {PANEL_A_HEIGHT_CM:.1f} cm): {fig5a_base.with_suffix('.svg')}")
    if selected:
        print(f"[Saved] Figure 5b ({FIG_WIDTH_CM:.1f} x {PANEL_B_HEIGHT_CM:.1f} cm, tracts={selected}): {fig5b_base.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
