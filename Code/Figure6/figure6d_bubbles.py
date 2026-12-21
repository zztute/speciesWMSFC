"""Figure 6 (Step 3): Plot Panel d (GO/KEGG enrichment bubble charts).

Reads Metascape Top 20 enrichment cluster tables (Excel or CSV) for positive
and negative PLS1 gene sets and exports a side-by-side editable Arial vector
bubble figure with a shared Count size legend and per-panel colorbars.

Written by Junrui Zhang, 2026
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Use non-interactive backend for headless rendering
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator


# =============================================================================
# Paths and Key Parameters
# =============================================================================
POS_ENRICHMENT_PATH = Path("path/to/metascape/GO_KEGG_results_pos/Top20_clusters.xlsx")
NEG_ENRICHMENT_PATH = Path("path/to/metascape/GO_KEGG_results_neg/Top20_clusters.xlsx")
OUTPUT_DIR = Path("path/to/output/Figure6/figures")

# Core figure settings
FIG_WIDTH_CM = 20.0
FIG_HEIGHT_CM = 8.4
TOP_N_TERMS = 20
SIZE_LEGEND_VALUES = (30, 20, 10)
EXPORT_INDIVIDUAL_PANELS = False
EXPORT_FORMATS = (".svg", ".pdf", ".png")
PNG_DPI = 600


# =============================================================================
# Styling Constants
# =============================================================================
CM_TO_INCH = 1.0 / 2.54
RED_CMAP = LinearSegmentedColormap.from_list("pos_red", ["#F8D9DA", "#E31A1C"], N=256)
BLUE_CMAP = LinearSegmentedColormap.from_list("neg_blue", ["#D8EBF6", "#1F78B4"], N=256)


# =============================================================================
# Data Loading
# =============================================================================
def load_metascape_table(path: Path, top_n: int = TOP_N_TERMS) -> pd.DataFrame:
    """Load Metascape GO/KEGG summary table (Excel or CSV) and standardize columns."""
    if not path.exists():
        raise FileNotFoundError(f"Enrichment table not found: {path}")

    df = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
    cols = {str(c).strip().casefold(): c for c in df.columns}

    desc_col = next((cols[k] for k in ("description", "term", "pathway") if k in cols), None)
    count_col = next((cols[k] for k in ("count", "gene_count", "in_term") if k in cols), None)
    q_col = next((cols[k] for k in ("log10(q)", "log(q-value)", "log10_q", "neg_log10_q") if k in cols), None)
    cat_col = next((cols[k] for k in ("category", "database") if k in cols), None)

    if desc_col is None or count_col is None or q_col is None:
        raise ValueError(f"{path.name}: expected Description, Count, and Log10(q) columns; got {list(df.columns)}")

    out = pd.DataFrame({
        "description": df[desc_col].astype(str).str.strip(),
        "raw_q": pd.to_numeric(df[q_col], errors="coerce"),
        "count": pd.to_numeric(df[count_col], errors="coerce"),
    })

    # Prepend GO/KEGG prefix when category column is provided and not already in description
    if cat_col is not None:
        cats = df[cat_col].astype(str).str.strip()
        prefixed = []
        for cat, desc in zip(cats, out["description"]):
            if desc.startswith(("GO:", "KEGG:")):
                prefixed.append(desc)
            elif "kegg" in cat.lower():
                prefixed.append(f"KEGG: {desc}")
            elif "go" in cat.lower():
                prefixed.append(f"GO: {desc}")
            else:
                prefixed.append(desc)
        out["description"] = prefixed

    out = out.dropna(subset=["description", "raw_q", "count"]).copy()
    # Metascape stores negative Log10(q); flip sign if values are <= 0
    out["neg_log10_q"] = -out["raw_q"] if float(out["raw_q"].median()) <= 0 else out["raw_q"]
    out = out.sort_values("neg_log10_q", ascending=False).head(int(top_n))
    # Reverse so the most significant term sits at the top of the y-axis
    return out.iloc[::-1].reset_index(drop=True)


# =============================================================================
# Plotting Functions
# =============================================================================
def apply_rcparams() -> None:
    """Set editable Arial vector fonts and axis styling."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 6.4,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 5.8,
        "axes.linewidth": 0.60,
        "xtick.major.width": 0.60,
        "ytick.major.width": 0.60,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.0,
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
    """Save figure at exact physical dimensions in configured formats."""
    output_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in EXPORT_FORMATS:
        target = output_base.with_suffix(ext)
        kwargs = {"dpi": PNG_DPI} if ext.lower() == ".png" else {}
        fig.savefig(target, **kwargs)
        if ext.lower() == ".svg":
            enforce_svg_arial_font(target)
    plt.close(fig)


def _count_to_area(counts: np.ndarray, max_ref: float = 30.0) -> np.ndarray:
    """Scale gene counts cleanly to scatter marker areas (pt^2)."""
    clipped = np.clip(np.asarray(counts, dtype=float), 1.0, max_ref)
    return 14.0 + (clipped / max_ref) * 86.0


def draw_bubble_panel(
    ax: plt.Axes,
    cax: plt.Axes,
    df: pd.DataFrame,
    cmap: LinearSegmentedColormap,
    max_count_ref: float,
) -> None:
    """Draw one GO/KEGG bubble panel with vertical -log10(p_FDR) colorbar."""
    ax.set_facecolor("white")
    x = df["neg_log10_q"].to_numpy(dtype=float)
    y = np.arange(len(df), dtype=float)
    sizes = _count_to_area(df["count"].to_numpy(dtype=float), max_ref=max_count_ref)

    vmin, vmax = float(x.min()), float(x.max())
    if np.isclose(vmin, vmax):
        vmin, vmax = vmin - 0.5, vmax + 0.5
    norm = Normalize(vmin=vmin, vmax=vmax)

    ax.scatter(x, y, s=sizes, c=x, cmap=cmap, norm=norm, edgecolors="none", alpha=0.95, zorder=3)
    ax.grid(axis="both", color="#E2E8F0", linewidth=0.45, zorder=1)

    pad_x = max((vmax - vmin) * 0.14, 0.25)
    ax.set_xlim(vmin - pad_x, vmax + pad_x)
    ax.set_ylim(-0.7, len(df) - 0.3)
    ax.set_yticks(y)
    ax.set_yticklabels(df["description"].tolist(), fontsize=5.6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_xlabel(r"$-\log_{10}(p_{\mathrm{FDR}})$", fontsize=7.0, labelpad=2.5)
    ax.tick_params(axis="both", pad=2.0, colors="#111111")

    for sp in ax.spines.values():
        sp.set_color("#333333")
        sp.set_linewidth(0.55)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = plt.colorbar(sm, cax=cax, orientation="vertical")
    cb.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    cb.ax.tick_params(labelsize=5.8, length=2.0, width=0.50, pad=1.5, colors="#111111")
    cb.set_label(r"$-\log_{10}(p_{\mathrm{FDR}})$", fontsize=6.6, labelpad=3.0)
    cb.outline.set_linewidth(0.50)
    cb.outline.set_edgecolor("#333333")


def plot_combined_figure6d(pos_df: pd.DataFrame, neg_df: pd.DataFrame, output_base: Path) -> None:
    """Plot Figure 6d with positive (left) and negative (right) bubble panels and shared legend."""
    apply_rcparams()
    max_ref = float(max(SIZE_LEGEND_VALUES))

    fig = plt.figure(figsize=(FIG_WIDTH_CM * CM_TO_INCH, FIG_HEIGHT_CM * CM_TO_INCH))
    fig.patch.set_facecolor("white")

    # Left panel (positive PLS1) + colorbar
    ax_pos = fig.add_axes([0.275, 0.13, 0.130, 0.82])
    cax_pos = fig.add_axes([0.413, 0.13, 0.014, 0.82])
    draw_bubble_panel(ax_pos, cax_pos, pos_df, RED_CMAP, max_ref)

    # Center shared Count size legend
    ax_leg = fig.add_axes([0.465, 0.36, 0.070, 0.30])
    ax_leg.set_facecolor("white")
    ax_leg.set_xlim(0.0, 1.0)
    ax_leg.set_ylim(0.0, 1.0)
    ax_leg.set_xticks([])
    ax_leg.set_yticks([])
    for sp in ax_leg.spines.values():
        sp.set_color("#94A3B8")
        sp.set_linewidth(0.55)
    ax_leg.text(0.50, 0.88, "Count", ha="center", va="center", fontsize=6.4, color="#111111")
    y_leg = np.linspace(0.64, 0.16, len(SIZE_LEGEND_VALUES))
    for y_pos, cnt in zip(y_leg, SIZE_LEGEND_VALUES):
        ax_leg.scatter(0.32, y_pos, s=_count_to_area(np.array([cnt]), max_ref)[0], color="#B8BDC4", edgecolors="none")
        ax_leg.text(0.66, y_pos, str(int(cnt)), ha="left", va="center", fontsize=6.0, color="#111111")

    # Right panel (negative PLS1) + colorbar
    ax_neg = fig.add_axes([0.790, 0.13, 0.130, 0.82])
    cax_neg = fig.add_axes([0.928, 0.13, 0.014, 0.82])
    draw_bubble_panel(ax_neg, cax_neg, neg_df, BLUE_CMAP, max_ref)

    save_figure(fig, output_base)


def plot_single_bubble(df: pd.DataFrame, cmap: LinearSegmentedColormap, output_base: Path) -> None:
    """Export one standalone bubble panel (10.0 cm wide)."""
    apply_rcparams()
    max_ref = float(max(SIZE_LEGEND_VALUES))

    fig = plt.figure(figsize=(10.5 * CM_TO_INCH, FIG_HEIGHT_CM * CM_TO_INCH))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.54, 0.13, 0.27, 0.82])
    cax = fig.add_axes([0.825, 0.13, 0.028, 0.82])
    draw_bubble_panel(ax, cax, df, cmap, max_ref)
    save_figure(fig, output_base)


# =============================================================================
# CLI Entry Point
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Figure 6 Step 3: Plot GO/KEGG enrichment bubble charts.")
    parser.add_argument("--pos-table", type=Path, default=POS_ENRICHMENT_PATH, help="Positive Metascape table.")
    parser.add_argument("--neg-table", type=Path, default=NEG_ENRICHMENT_PATH, help="Negative Metascape table.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory.")
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pos_df = load_metascape_table(args.pos_table, TOP_N_TERMS)
    neg_df = load_metascape_table(args.neg_table, TOP_N_TERMS)

    plot_combined_figure6d(pos_df, neg_df, out_dir / "Figure6d_go_kegg_bubbles")
    if EXPORT_INDIVIDUAL_PANELS:
        plot_single_bubble(pos_df, RED_CMAP, out_dir / "Figure6d_go_kegg_positive")
        plot_single_bubble(neg_df, BLUE_CMAP, out_dir / "Figure6d_go_kegg_negative")

    print(f"[Saved] Figure 6d bubble chart in {out_dir} ({FIG_WIDTH_CM:.1f} cm x {FIG_HEIGHT_CM:.1f} cm)")


if __name__ == "__main__":
    main()
