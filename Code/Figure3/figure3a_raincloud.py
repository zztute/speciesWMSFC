"""Plot Figure 3a: Cross-species raincloud distributions of tract-wise WM-SFC AUC.

Generates side-by-side raincloud plots (scatter, boxplot, and half-violin KDE)
ranking 18 homologous white matter tracts by WM-SFC AUC in humans and macaques.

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
OUTPUT_DIR = Path("path/to/output/Figure3a")
PRECOMPUTED_AUC_CSV: Path | None = None

# Human cohort to plot: "HZNU" or "HSPH"
HUMAN_COHORT = "HZNU"

# Core figure and ranking settings
SUBPLOT_WIDTH_CM = 10.0
FIG_HEIGHT_CM = 5.8
SORT_BY = "mean"  # "mean" or "median"
Y_LIM_OVERRIDE: tuple[float, float] | None = None
Y_TICK_STEP = 0.1
EXPORT_INDIVIDUAL_PANELS = True
PNG_DPI = 600


# =============================================================================
# Tract Definitions and Styling Constants
# =============================================================================
CM_TO_INCH = 1.0 / 2.54
TOTAL_WIDTH_CM = SUBPLOT_WIDTH_CM * 2.0
HSPH_SUBJECT_IDS = {f"sub-{n:03d}" for n in range(11, 25)}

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
# Data Loading and AUC Computation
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


# =============================================================================
# Raincloud Density and Jitter Helpers
# =============================================================================
def gaussian_kde_1d(
    values: np.ndarray,
    grid_points: int = 160,
    bw_scale: float = 0.95,
    lower_bound: float = 0.0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute peak-normalized 1D Gaussian KDE using Silverman's rule."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = vals.size
    if n < 2:
        return None, None

    std = float(np.std(vals, ddof=1))
    iqr = float(np.subtract(*np.percentile(vals, [75, 25])))
    sigma = min(std, iqr / 1.349) if (iqr > 0 and std > 0) else max(std, 1e-4)
    if sigma <= 1e-9:
        sigma = 0.01
    bw = max(1.06 * sigma * (n ** (-0.2)) * bw_scale, 1e-4)

    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    pad = min(1.8 * bw, max(0.30 * (vmax - vmin), 1.35 * bw))
    y_lo = max(lower_bound, vmin - pad)
    y_hi = vmax + pad
    if y_hi <= y_lo:
        y_hi = y_lo + 0.02

    grid = np.linspace(y_lo, y_hi, grid_points)
    diffs = (grid[:, None] - vals[None, :]) / bw
    density = np.exp(-0.5 * diffs * diffs).mean(axis=1) / (bw * np.sqrt(2.0 * np.pi))
    max_d = float(density.max())
    if max_d > 0:
        density /= max_d
    return grid, density


def deterministic_rain_offsets(
    values: np.ndarray,
    y_span: float,
    max_half_width: float = 0.075,
    min_dy_frac: float = 0.036,
) -> np.ndarray:
    """Compute deterministic horizontal offsets to avoid point overlap."""
    n = values.size
    if n <= 1:
        return np.zeros(n, dtype=float)
    order = np.argsort(values)
    offsets = np.zeros(n, dtype=float)
    min_dy = max(y_span * min_dy_frac, 1e-9)

    clusters: list[list[int]] = []
    cur = [int(order[0])]
    for idx in order[1:]:
        if abs(values[int(idx)] - values[cur[-1]]) < min_dy:
            cur.append(int(idx))
        else:
            clusters.append(cur)
            cur = [int(idx)]
    clusters.append(cur)

    for cl in clusters:
        k = len(cl)
        if k == 1:
            offsets[cl[0]] = 0.0
        else:
            step = min(0.048, (2.0 * max_half_width) / max(k - 1, 1))
            pos = (np.arange(k, dtype=float) - 0.5 * (k - 1)) * step
            for idx, dx in zip(cl, pos):
                offsets[idx] = float(dx)
    return offsets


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
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 7.0,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def compute_common_ylim(df_a: pd.DataFrame, df_b: pd.DataFrame) -> tuple[float, float]:
    """Determine shared y-axis limits across species."""
    if Y_LIM_OVERRIDE is not None:
        return Y_LIM_OVERRIDE
    vals = pd.concat([df_a["normalized_sfc_auc"], df_b["normalized_sfc_auc"]]).dropna()
    vmax = float(vals.max()) if len(vals) else 0.4
    if vmax <= 0.39:
        return (0.0, 0.4)
    y_hi = float(np.ceil((vmax * 1.06) / 0.05) * 0.05)
    return (0.0, y_hi)


def draw_raincloud_panel(
    ax: plt.Axes,
    sub_df: pd.DataFrame,
    title_text: str,
    y_lim: tuple[float, float],
    show_ylabel: bool = True,
) -> list[str]:
    """Draw ranked 18-tract raincloud panel (scatter, boxplot, half-violin)."""
    ax.set_facecolor("white")

    agg_series = (
        sub_df.groupby("tract")["normalized_sfc_auc"].median()
        if SORT_BY == "median"
        else sub_df.groupby("tract")["normalized_sfc_auc"].mean()
    )
    order = agg_series.reindex(TRACTS).sort_values(ascending=False, kind="stable").index.tolist()

    y_lo, y_hi = y_lim
    y_span = max(y_hi - y_lo, 1e-6)

    scatter_shift = -0.27
    box_width = 0.17
    kde_base_shift = 0.12
    kde_max_width = 0.30

    for idx, tract in enumerate(order):
        vals = sub_df.loc[sub_df["tract"] == tract, "normalized_sfc_auc"].dropna().to_numpy(dtype=float)
        if vals.size == 0:
            continue
        col = TRACT_COLORS[tract]

        # Subject scatter points
        dx = deterministic_rain_offsets(vals, y_span=y_span)
        ax.scatter(
            np.full_like(vals, idx + scatter_shift) + dx,
            vals,
            s=5.8,
            facecolor=col,
            edgecolor="white",
            linewidths=0.28,
            alpha=0.90,
            zorder=4,
        )

        # Compact boxplot
        ax.boxplot(
            [vals],
            positions=[idx],
            widths=box_width,
            patch_artist=True,
            showfliers=False,
            whis=1.5,
            medianprops={"color": col, "linewidth": 1.15, "solid_capstyle": "butt"},
            whiskerprops={"color": col, "linewidth": 0.70},
            capprops={"color": col, "linewidth": 0.70},
            boxprops={"facecolor": (*col, 0.35), "edgecolor": col, "linewidth": 0.75},
            zorder=3,
        )

        # Half-violin density curve
        grid, dens = gaussian_kde_1d(vals, lower_bound=y_lo)
        if grid is not None and dens is not None:
            mask = (grid >= y_lo) & (grid <= y_hi)
            grid_c, dens_c = grid[mask], dens[mask]
            if grid_c.size >= 2:
                x_base = idx + kde_base_shift
                x_right = x_base + dens_c * kde_max_width
                ax.fill_betweenx(grid_c, x_base, x_right, facecolor=col, edgecolor="none", alpha=0.38, zorder=2)
                ax.plot(x_right, grid_c, color=col, linewidth=0.65, alpha=0.95, zorder=2.5)
                ax.plot([x_base, x_base], [grid_c[0], grid_c[-1]], color=col, linewidth=0.45, alpha=0.65, zorder=2.5)

    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.62, len(order) - 0.32)
    ax.set_ylim(y_lo, y_hi)
    ax.yaxis.set_major_locator(MultipleLocator(Y_TICK_STEP))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.tick_params(axis="both", colors="#111111", pad=2.0)
    ax.set_title(title_text, loc="left", fontsize=8.2, fontweight="bold", pad=5, color="#111111")
    if show_ylabel:
        ax.set_ylabel("WM-SFC AUC", labelpad=4)

    return order


def save_raincloud_figures(
    human_df: pd.DataFrame,
    macaque_df: pd.DataFrame,
    human_title: str,
    macaque_title: str,
    output_dir: Path,
    stem: str,
    export_individual: bool = True,
) -> pd.DataFrame:
    """Export combined 2-panel figure, optional single panels, and summary table."""
    apply_rcparams()
    y_lim = compute_common_ylim(human_df, macaque_df)

    left_pad_cm, right_pad_cm = 1.20, 0.25
    bottom_pad_cm, top_pad_cm = 1.15, 0.55
    box_w_cm = SUBPLOT_WIDTH_CM - left_pad_cm - right_pad_cm
    box_h_cm = FIG_HEIGHT_CM - bottom_pad_cm - top_pad_cm

    # Combined figure
    fig = plt.figure(figsize=(TOTAL_WIDTH_CM * CM_TO_INCH, FIG_HEIGHT_CM * CM_TO_INCH))
    fig.patch.set_facecolor("white")

    ax_h = fig.add_axes([
        left_pad_cm / TOTAL_WIDTH_CM, bottom_pad_cm / FIG_HEIGHT_CM,
        box_w_cm / TOTAL_WIDTH_CM, box_h_cm / FIG_HEIGHT_CM,
    ])
    ax_m = fig.add_axes([
        (SUBPLOT_WIDTH_CM + left_pad_cm) / TOTAL_WIDTH_CM, bottom_pad_cm / FIG_HEIGHT_CM,
        box_w_cm / TOTAL_WIDTH_CM, box_h_cm / FIG_HEIGHT_CM,
    ])

    order_h = draw_raincloud_panel(ax_h, human_df, human_title, y_lim=y_lim)
    order_m = draw_raincloud_panel(ax_m, macaque_df, macaque_title, y_lim=y_lim)

    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        save_kwargs = {"dpi": PNG_DPI} if ext == "png" else {}
        fig.savefig(output_dir / f"{stem}.{ext}", **save_kwargs)
    plt.close(fig)

    # Individual species panels
    if export_individual:
        for sub_df, title_txt, tag in [
            (human_df, human_title, "Human"),
            (macaque_df, macaque_title, "Macaque"),
        ]:
            fig_s = plt.figure(figsize=(SUBPLOT_WIDTH_CM * CM_TO_INCH, FIG_HEIGHT_CM * CM_TO_INCH))
            fig_s.patch.set_facecolor("white")
            ax_s = fig_s.add_axes([
                left_pad_cm / SUBPLOT_WIDTH_CM, bottom_pad_cm / FIG_HEIGHT_CM,
                box_w_cm / SUBPLOT_WIDTH_CM, box_h_cm / FIG_HEIGHT_CM,
            ])
            draw_raincloud_panel(ax_s, sub_df, title_txt, y_lim=y_lim)
            for ext in ("svg", "png"):
                save_kwargs = {"dpi": PNG_DPI} if ext == "png" else {}
                fig_s.savefig(output_dir / f"{stem}_{tag}.{ext}", **save_kwargs)
            plt.close(fig_s)

    # Ranking summary statistics
    summary_rows = []
    for label, sub_df, ord_list in [("Human", human_df, order_h), ("Macaque", macaque_df, order_m)]:
        for rank, tract in enumerate(ord_list, start=1):
            v = sub_df.loc[sub_df["tract"] == tract, "normalized_sfc_auc"].dropna().to_numpy(dtype=float)
            q25, q50, q75 = np.percentile(v, [25, 50, 75]) if v.size else (np.nan, np.nan, np.nan)
            summary_rows.append({
                "panel": stem,
                "group": label,
                "rank": rank,
                "tract": tract,
                "n_valid": int(v.size),
                "mean": float(np.mean(v)) if v.size else np.nan,
                "sd": float(np.std(v, ddof=1)) if v.size > 1 else np.nan,
                "median": float(q50),
                "q25": float(q25),
                "q75": float(q75),
                "min": float(np.min(v)) if v.size else np.nan,
                "max": float(np.max(v)) if v.size else np.nan,
            })
    return pd.DataFrame(summary_rows)


# =============================================================================
# CLI Entry Point
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 3a tract-wise WM-SFC AUC raincloud plots.")
    parser.add_argument("--human-csv", type=Path, default=HUMAN_DATA_PATH, help="Path to human AFQ CSV.")
    parser.add_argument("--macaque-csv", type=Path, default=MACAQUE_DATA_PATH, help="Path to macaque AFQ CSV.")
    parser.add_argument("--auc-csv", type=Path, default=PRECOMPUTED_AUC_CSV, help="Optional precomputed AUC CSV.")
    parser.add_argument("--cohort", choices=["HZNU", "HSPH"], default=HUMAN_COHORT, help="Human cohort to plot.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory.")
    args = parser.parse_args()

    cohort = args.cohort.upper()
    human_df, macaque_df = load_auc_table(args.human_csv, args.macaque_csv, cohort, args.auc_csv)
    if human_df.empty or macaque_df.empty:
        raise ValueError(f"Both {cohort} human and macaque cohorts must be non-empty.")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = "Figure3a" if cohort == "HZNU" else "Figure3a_HSPH"
    human_label = f"Human ($n$ = {human_df['subject'].nunique()})" if cohort == "HZNU" else f"Human HSPH ($n$ = {human_df['subject'].nunique()})"
    macaque_label = f"Macaque ($n$ = {macaque_df['subject'].nunique()})"

    summary = save_raincloud_figures(
        human_df=human_df,
        macaque_df=macaque_df,
        human_title=human_label,
        macaque_title=macaque_label,
        output_dir=output_dir,
        stem=stem,
        export_individual=EXPORT_INDIVIDUAL_PANELS,
    )
    summary.to_csv(output_dir / f"{stem}_ranking_summary.csv", index=False, encoding="utf-8-sig")
    print(f"[Saved] {stem} raincloud outputs in {output_dir}")


if __name__ == "__main__":
    main()
