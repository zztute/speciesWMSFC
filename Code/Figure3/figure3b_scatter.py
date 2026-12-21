"""Plot Figure 3b: Cross-species WM-SFC AUC scatter plot.

Generates a square vector scatter plot comparing tract-wise mean WM-SFC AUC
between macaques (x-axis) and humans (y-axis) across 18 homologous tracts.

Written by Junrui Zhang, 2026
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import numpy as np
import pandas as pd


# =============================================================================
# Paths and Key Parameters
# =============================================================================
HUMAN_DATA_PATH = Path("path/to/human_data/Human_AFQ_Data.csv")
MACAQUE_DATA_PATH = Path("path/to/macaque_data/Macaque_AFQ_Data.csv")
OUTPUT_DIR = Path("path/to/output/Figure3b")
PRECOMPUTED_AUC_CSV: Path | None = None

# Human cohort to plot: "HZNU" or "HSPH"
HUMAN_COHORT = "HZNU"

# Core figure and plot settings
FIG_WIDTH_CM = 6.0
FIG_HEIGHT_CM = 5.8
X_SPECIES = "Macaque"  # "Macaque" or "Human"
SHADE_STYLE = "triangle"  # "triangle", "diagonal_band", "reg_ci", or "none"
AXIS_LIM_OVERRIDE: tuple[float, float] | None = None
MAJOR_TICK_STEP = 0.05
SHOW_SEM_ERRORBARS = False
LABEL_MODE = "none"  # "none", "divergent", or "all"
PNG_DPI = 600


# =============================================================================
# Tract Definitions and Styling Constants
# =============================================================================
CM_TO_INCH = 1.0 / 2.54
HSPH_SUBJECT_IDS = {f"sub-{n:03d}" for n in range(11, 25)}
DIVERGENT_TRACTS = {"AF_L", "AF_R", "ATR_L", "ATR_R", "SLF_L", "SLF_R", "UNC_R", "FcMi"}

BAND_HALF_WIDTH: float | None = 0.025
BAND_COLOR = "#CBD5E1"
BAND_ALPHA = 0.35
UPPER_TRIANGLE_COLOR = "#FDE8E8"
UPPER_TRIANGLE_ALPHA = 0.45
LOWER_TRIANGLE_COLOR = "#E8F1FA"
LOWER_TRIANGLE_ALPHA = 0.45
REG_LINE_COLOR = "#334155"
REG_CI_COLOR = "#94A3B8"
REG_CI_ALPHA = 0.28
MARKER_SIZE = 58.0
MARKER_EDGE_WIDTH = 0.75
SHOW_MINOR_TICKS = True
SHOW_IDENTITY_TEXT = True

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
# Data Loading and Summary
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


def load_auc_table(
    human_csv: Path,
    macaque_csv: Path,
    human_cohort: str = HUMAN_COHORT,
    auc_csv: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load human (selected cohort) and macaque AUC tables."""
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
        macaque_df = auc.loc[auc["cohort"].astype(str).str.casefold() == "macaque"].copy()
        return human_df, macaque_df

    human_df = load_auc(human_csv, "Human", human_cohort=cohort)
    macaque_df = load_auc(macaque_csv, "Macaque")
    return human_df, macaque_df


def summarize_tract_means(human_df: pd.DataFrame, macaque_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-tract mean, SD, SEM, and sample size per species."""
    h_grp = human_df.groupby("tract")["normalized_sfc_auc"]
    m_grp = macaque_df.groupby("tract")["normalized_sfc_auc"]
    summary = pd.DataFrame({
        "tract": TRACTS,
        "human_mean": h_grp.mean().reindex(TRACTS).to_numpy(dtype=float),
        "human_sd": h_grp.std(ddof=1).reindex(TRACTS).to_numpy(dtype=float),
        "human_sem": h_grp.sem().reindex(TRACTS).to_numpy(dtype=float),
        "human_n": h_grp.count().reindex(TRACTS).to_numpy(dtype=int),
        "macaque_mean": m_grp.mean().reindex(TRACTS).to_numpy(dtype=float),
        "macaque_sd": m_grp.std(ddof=1).reindex(TRACTS).to_numpy(dtype=float),
        "macaque_sem": m_grp.sem().reindex(TRACTS).to_numpy(dtype=float),
        "macaque_n": m_grp.count().reindex(TRACTS).to_numpy(dtype=int),
    })
    summary["diff_human_minus_macaque"] = summary["human_mean"] - summary["macaque_mean"]
    return summary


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
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.minor.width": 0.55,
        "ytick.minor.width": 0.55,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.7,
        "ytick.minor.size": 1.7,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def compute_square_limits(summary: pd.DataFrame) -> tuple[float, float]:
    """Compute symmetric axis limits aligned to MAJOR_TICK_STEP."""
    if AXIS_LIM_OVERRIDE is not None:
        return AXIS_LIM_OVERRIDE
    if SHOW_SEM_ERRORBARS:
        vals_lo = np.concatenate([
            summary["human_mean"] - summary["human_sem"],
            summary["macaque_mean"] - summary["macaque_sem"],
        ])
        vals_hi = np.concatenate([
            summary["human_mean"] + summary["human_sem"],
            summary["macaque_mean"] + summary["macaque_sem"],
        ])
    else:
        vals_lo = np.concatenate([summary["human_mean"], summary["macaque_mean"]])
        vals_hi = vals_lo

    vmin, vmax = float(np.nanmin(vals_lo)), float(np.nanmax(vals_hi))
    pad = max(vmax - vmin, 0.05) * 0.12
    step = MAJOR_TICK_STEP
    lo = max(0.0, float(np.floor((vmin - pad) / step) * step))
    hi = float(np.ceil((vmax + pad) / step) * step)
    if hi - lo < 3 * step:
        hi = lo + 3 * step
    return (round(lo, 6), round(hi, 6))


def draw_shading(
    ax: plt.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    lim_lo: float,
    lim_hi: float,
    shade_style: str,
) -> None:
    """Draw background shading behind diagonal line and points."""
    x_grid = np.linspace(lim_lo, lim_hi, 200)

    if shade_style == "diagonal_band":
        hw = BAND_HALF_WIDTH if BAND_HALF_WIDTH is not None else float(np.nanstd(ys - xs, ddof=1))
        ax.fill_between(
            x_grid,
            np.clip(x_grid - hw, lim_lo, lim_hi),
            np.clip(x_grid + hw, lim_lo, lim_hi),
            facecolor=BAND_COLOR, edgecolor="none", alpha=BAND_ALPHA, zorder=0.5,
        )
    elif shade_style == "triangle":
        if UPPER_TRIANGLE_COLOR:
            ax.fill_between(
                x_grid, x_grid, lim_hi,
                facecolor=UPPER_TRIANGLE_COLOR, edgecolor="none", alpha=UPPER_TRIANGLE_ALPHA, zorder=0.5,
            )
        if LOWER_TRIANGLE_COLOR:
            ax.fill_between(
                x_grid, lim_lo, x_grid,
                facecolor=LOWER_TRIANGLE_COLOR, edgecolor="none", alpha=LOWER_TRIANGLE_ALPHA, zorder=0.5,
            )
    elif shade_style == "reg_ci":
        ok = np.isfinite(xs) & np.isfinite(ys)
        x_v, y_v = xs[ok], ys[ok]
        n = x_v.size
        if n >= 3:
            slope, intercept = np.polyfit(x_v, y_v, 1)
            x_fit = np.linspace(float(x_v.min()), float(x_v.max()), 160)
            y_hat = slope * x_v + intercept
            y_fit = slope * x_fit + intercept
            s_err = np.sqrt(np.sum((y_v - y_hat) ** 2) / (n - 2))
            x_mean = float(np.mean(x_v))
            sxx = float(np.sum((x_v - x_mean) ** 2))
            try:
                from scipy.stats import t as student_t
                t_crit = float(student_t.ppf(0.975, df=n - 2))
            except Exception:
                t_crit = 2.119905 if (n - 2) == 16 else 2.0
            ci = t_crit * s_err * np.sqrt(1.0 / n + ((x_fit - x_mean) ** 2) / max(sxx, 1e-12))
            ax.fill_between(
                x_fit,
                np.clip(y_fit - ci, lim_lo, lim_hi),
                np.clip(y_fit + ci, lim_lo, lim_hi),
                facecolor=REG_CI_COLOR, edgecolor="none", alpha=REG_CI_ALPHA, zorder=0.6,
            )
            ax.plot(x_fit, y_fit, color=REG_LINE_COLOR, linewidth=0.95, linestyle="-", zorder=1.5)


def place_tract_labels(
    ax: plt.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    tracts: list[str],
    axis_lim: tuple[float, float],
) -> None:
    """Place optional tract labels with simple collision repulsion."""
    span = axis_lim[1] - axis_lim[0]
    chosen = [
        i for i, t in enumerate(tracts)
        if (LABEL_MODE == "all") or (LABEL_MODE == "divergent" and t in DIVERGENT_TRACTS)
    ]
    if not chosen:
        return

    lx = np.array([xs[i] for i in chosen], dtype=float)
    ly = np.array([ys[i] for i in chosen], dtype=float)
    tx = lx + np.where(lx >= ly, 0.032 * span, -0.032 * span)
    ty = ly + np.where(lx >= ly, -0.032 * span, 0.032 * span)

    min_dx, min_dy = 0.13 * span, 0.068 * span
    margin_lo, margin_hi = axis_lim[0] + 0.04 * span, axis_lim[1] - 0.04 * span
    for _ in range(80):
        for a in range(len(chosen)):
            for b in range(a + 1, len(chosen)):
                dx, dy = tx[b] - tx[a], ty[b] - ty[a]
                if abs(dx) < min_dx and abs(dy) < min_dy:
                    push_y = (min_dy - abs(dy)) * 0.35 * (1.0 if dy >= 0 else -1.0)
                    push_x = (min_dx - abs(dx)) * 0.15 * (1.0 if dx >= 0 else -1.0)
                    ty[a] -= push_y
                    ty[b] += push_y
                    tx[a] -= push_x
                    tx[b] += push_x
        tx = np.clip(tx, margin_lo, margin_hi)
        ty = np.clip(ty, margin_lo, margin_hi)

    for k, i in enumerate(chosen):
        ax.annotate(
            tracts[i],
            xy=(lx[k], ly[k]),
            xytext=(tx[k], ty[k]),
            fontsize=5.8,
            color="#1E293B",
            ha="left" if tx[k] >= lx[k] else "right",
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.45, "shrinkA": 1.0, "shrinkB": 3.5},
            zorder=5,
        )


def plot_scatter_figure(
    summary: pd.DataFrame,
    output_dir: Path,
    stem: str,
    x_label: str,
    y_label: str,
    shade_style: str = SHADE_STYLE,
) -> None:
    """Render square cross-species scatter plot and save SVG, PDF, PNG."""
    apply_rcparams()
    lim_lo, lim_hi = compute_square_limits(summary)

    left_pad_cm, right_pad_cm = 1.35, 0.45
    bottom_pad_cm, top_pad_cm = 1.15, 0.45
    box_side_cm = min(
        FIG_WIDTH_CM - left_pad_cm - right_pad_cm,
        FIG_HEIGHT_CM - bottom_pad_cm - top_pad_cm,
    )
    extra_x = (FIG_WIDTH_CM - left_pad_cm - right_pad_cm - box_side_cm) * 0.5
    extra_y = (FIG_HEIGHT_CM - bottom_pad_cm - top_pad_cm - box_side_cm) * 0.5

    fig = plt.figure(figsize=(FIG_WIDTH_CM * CM_TO_INCH, FIG_HEIGHT_CM * CM_TO_INCH))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([
        (left_pad_cm + extra_x) / FIG_WIDTH_CM,
        (bottom_pad_cm + extra_y) / FIG_HEIGHT_CM,
        box_side_cm / FIG_WIDTH_CM,
        box_side_cm / FIG_HEIGHT_CM,
    ])
    ax.set_facecolor("white")

    if X_SPECIES.casefold() == "macaque":
        xs, ys = summary["macaque_mean"].to_numpy(float), summary["human_mean"].to_numpy(float)
        xerr, yerr = summary["macaque_sem"].to_numpy(float), summary["human_sem"].to_numpy(float)
    else:
        xs, ys = summary["human_mean"].to_numpy(float), summary["macaque_mean"].to_numpy(float)
        xerr, yerr = summary["human_sem"].to_numpy(float), summary["macaque_sem"].to_numpy(float)

    tracts = summary["tract"].tolist()

    # Shading and identity line
    draw_shading(ax, xs, ys, lim_lo, lim_hi, shade_style=shade_style)
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="#64748B", linewidth=0.85, linestyle="--", zorder=1.2)
    if SHOW_IDENTITY_TEXT:
        span = lim_hi - lim_lo
        ax.text(
            lim_hi - 0.11 * span, lim_hi - 0.04 * span, r"$y = x$",
            fontsize=6.8, color="#475569", ha="center", va="center",
            rotation=45, rotation_mode="anchor", zorder=2,
        )

    # Optional SEM error bars
    if SHOW_SEM_ERRORBARS:
        for i, tract in enumerate(tracts):
            ax.errorbar(
                xs[i], ys[i], xerr=xerr[i], yerr=yerr[i],
                fmt="none", ecolor=TRACT_COLORS[tract], elinewidth=0.65, alpha=0.45, capsize=0, zorder=2.5,
            )

    # Tract-colored scatter markers
    for i, tract in enumerate(tracts):
        ax.scatter(
            xs[i], ys[i], s=MARKER_SIZE, facecolor=TRACT_COLORS[tract],
            edgecolor="white", linewidths=MARKER_EDGE_WIDTH, alpha=0.95, zorder=4,
        )

    if LABEL_MODE != "none":
        place_tract_labels(ax, xs, ys, tracts, (lim_lo, lim_hi))

    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(MAJOR_TICK_STEP))
    ax.yaxis.set_major_locator(MultipleLocator(MAJOR_TICK_STEP))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    if SHOW_MINOR_TICKS:
        ax.xaxis.set_minor_locator(MultipleLocator(MAJOR_TICK_STEP / 2.0))
        ax.yaxis.set_minor_locator(MultipleLocator(MAJOR_TICK_STEP / 2.0))

    ax.set_xlabel(x_label, labelpad=4)
    ax.set_ylabel(y_label, labelpad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.tick_params(axis="both", which="major", colors="#111111", pad=2.5)
    ax.tick_params(axis="both", which="minor", colors="#475569")

    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        save_kwargs = {"dpi": PNG_DPI} if ext == "png" else {}
        fig.savefig(output_dir / f"{stem}.{ext}", **save_kwargs)
    plt.close(fig)


# =============================================================================
# CLI Entry Point
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 3b cross-species WM-SFC AUC scatter plot.")
    parser.add_argument("--human-csv", type=Path, default=HUMAN_DATA_PATH, help="Path to human AFQ CSV.")
    parser.add_argument("--macaque-csv", type=Path, default=MACAQUE_DATA_PATH, help="Path to macaque AFQ CSV.")
    parser.add_argument("--auc-csv", type=Path, default=PRECOMPUTED_AUC_CSV, help="Optional precomputed AUC CSV.")
    parser.add_argument("--cohort", choices=["HZNU", "HSPH"], default=HUMAN_COHORT, help="Human cohort to plot.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory.")
    parser.add_argument(
        "--shade-style",
        choices=["diagonal_band", "triangle", "reg_ci", "none"],
        default=SHADE_STYLE,
        help="Background shading style.",
    )
    args = parser.parse_args()

    cohort = args.cohort.upper()
    human_df, macaque_df = load_auc_table(args.human_csv, args.macaque_csv, cohort, args.auc_csv)
    if human_df.empty or macaque_df.empty:
        raise ValueError(f"Both {cohort} human and macaque cohorts must be non-empty.")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = summarize_tract_means(human_df, macaque_df)
    summary.insert(0, "cohort", cohort)

    h_vec = summary["human_mean"].to_numpy(dtype=float)
    m_vec = summary["macaque_mean"].to_numpy(dtype=float)
    cos_val = float(np.dot(h_vec, m_vec) / (np.linalg.norm(h_vec) * np.linalg.norm(m_vec)))
    print(f"[Info] {cohort} (n={human_df['subject'].nunique()}) vs Macaque (n={macaque_df['subject'].nunique()}) | cos = {cos_val:.6f}")

    if X_SPECIES.casefold() == "macaque":
        x_lbl, y_lbl = "Macaque WM-SFC AUC", "Human WM-SFC AUC"
    else:
        x_lbl, y_lbl = "Human WM-SFC AUC", "Macaque WM-SFC AUC"

    stem = "Figure3b" if cohort == "HZNU" else "Figure3b_HSPH"
    plot_scatter_figure(summary, output_dir, stem=stem, x_label=x_lbl, y_label=y_lbl, shade_style=args.shade_style)
    summary.to_csv(output_dir / f"{stem}_scatter_data.csv", index=False, encoding="utf-8-sig")
    print(f"[Saved] {stem} outputs in {output_dir}")


if __name__ == "__main__":
    main()
