"""Plot Figure 2: Human and macaque tract-wise WM-SFC profiles.

Generates a 2 x 9 multi-panel vector SVG (and optional PNG preview) comparing
mean +/- 1 SD tract-wise white matter structural-functional coupling (WM-SFC)
profiles across 18 homologous white matter tracts in humans and macaques.

Written by Junrui Zhang, 2026
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pandas as pd

# Use non-interactive backend for headless rendering
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter


# =============================================================================
# Paths and Key Parameters
# =============================================================================
HUMAN_DATA_PATH = Path("path/to/human_data/Human_AFQ_Data.csv")
MACAQUE_DATA_PATH = Path("path/to/macaque_data/Macaque_AFQ_Data.csv")
OUTPUT_SVG_PATH = Path("path/to/output/Figure2_SFC_profile.svg")

# Human cohort selection: "hznu" (primary), "hsph" (replication), or "all"
HUMAN_COHORT_MODE = "hznu"

# Output figure dimensions (cm) and export options
FIG_WIDTH_CM = 20.0
FIG_HEIGHT_CM = 8.2
Y_LIM = (0.0, 0.5)
Y_TICKS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SHOW_TITLE = True
SAVE_PNG_PREVIEW = True
PNG_DPI = 600


# =============================================================================
# Tract Definitions and Visual Styling
# =============================================================================
HSPH_SUBJECT_IDS = {f"sub-{n:03d}" for n in range(11, 25)}

TRACT_LAYOUT = {
    "AF_L": (0, 0),
    "AF_R": (0, 1),
    "ATR_L": (0, 2),
    "ATR_R": (0, 3),
    "CC_L": (0, 4),
    "CC_R": (0, 5),
    "CST_L": (0, 6),
    "CST_R": (0, 7),
    "FcMi": (0, 8),
    "IFOF_L": (1, 0),
    "IFOF_R": (1, 1),
    "ILF_L": (1, 2),
    "ILF_R": (1, 3),
    "SLF_L": (1, 4),
    "SLF_R": (1, 5),
    "UNC_L": (1, 6),
    "UNC_R": (1, 7),
    "FcMa": (1, 8),
}

TRACT_COLORS = {
    "AF_L": [0.035, 0.71, 0.796],
    "AF_R": [0.518, 0.855, 0.898],
    "ATR_L": [0.282, 0.561, 0.765],
    "ATR_R": [0.641, 0.78, 0.882],
    "CC_L": [0.188, 0.627, 0.196],
    "CC_R": [0.594, 0.814, 0.598],
    "CST_L": [1.0, 0.431, 0.004],
    "CST_R": [1.0, 0.716, 0.502],
    "IFOF_L": [0.51, 0.306, 0.702],
    "IFOF_R": [0.755, 0.653, 0.851],
    "ILF_L": [0.541, 0.337, 0.294],
    "ILF_R": [0.771, 0.669, 0.647],
    "SLF_L": [0.878, 0.4, 0.725],
    "SLF_R": [0.939, 0.7, 0.863],
    "UNC_L": [0.671, 0.678, 0.004],
    "UNC_R": [0.835, 0.839, 0.502],
    "FcMi": [0.604, 0.118, 0.125],
    "FcMa": [0.827, 0.153, 0.153],
}

# Map raw species-specific tract labels to harmonized tract IDs
TRACT_ALIASES = {
    "AF_L": "AF_L", "AF_R": "AF_R",
    "ATR_L": "ATR_L", "ATR_R": "ATR_R",
    "CC_L": "CC_L", "CC_R": "CC_R",
    "CST_L": "CST_L", "CST_R": "CST_R",
    "IFOF_L": "IFOF_L", "IFOF_R": "IFOF_R",
    "ILF_L": "ILF_L", "ILF_R": "ILF_R",
    "SLF_L": "SLF_L", "SLF_R": "SLF_R",
    "UNC_L": "UNC_L", "UNC_R": "UNC_R",
    "FcMi": "FcMi", "FcMa": "FcMa",
    "af_l": "AF_L", "af_r": "AF_R",
    "atr_l": "ATR_L", "atr_r": "ATR_R",
    "cbd_l": "CC_L", "cbd_r": "CC_R",
    "cst_l": "CST_L", "cst_r": "CST_R",
    "ifo_l": "IFOF_L", "ifo_r": "IFOF_R",
    "ilf_l": "ILF_L", "ilf_r": "ILF_R",
    "slf_l": "SLF_L", "slf_r": "SLF_R",
    "uf_l": "UNC_L", "uf_r": "UNC_R",
    "fmi": "FcMi", "fma": "FcMa",
}
TRACT_ALIASES_CASEFOLD = {k.casefold(): v for k, v in TRACT_ALIASES.items()}

SPECIES_DRAW_ORDER = ["Human", "Macaque"]
SPECIES_LINESTYLES = {"Human": "-", "Macaque": "--"}
SPECIES_LEGEND_LABELS = {"Human": "Adult", "Macaque": "Macaque"}


class VisualConfig:
    """Layout and typography settings for the figure canvas."""

    def __init__(self):
        self.tract_layout = TRACT_LAYOUT
        self.cm_to_inch = 1.0 / 2.54
        self.width_cm = FIG_WIDTH_CM
        self.height_cm = FIG_HEIGHT_CM
        self.figsize = (self.width_cm * self.cm_to_inch, self.height_cm * self.cm_to_inch)

        # Fixed subplot margins to preserve exact physical canvas dimensions
        self.left = 0.060
        self.right = 0.985
        self.top = 0.815
        self.bottom = 0.095
        self.hspace = 0.58
        self.wspace = 0.28
        self.grid_center_x = 0.5 * (self.left + self.right)

        # Axis limits and ticks
        self.ylim = Y_LIM
        self.xlim = (1, 100)
        self.xticks = [1, 50, 100]
        self.yticks = Y_TICKS
        self.aspect_ratio = 1.2

        # Line weights and font sizes
        self.linewidth = 1.05
        self.alpha = 0.9
        self.band_alpha = 0.10
        self.spine_linewidth = 0.65
        self.tick_length = 2.4
        self.title_fontsize = 7.5
        self.axis_label_fontsize = 7.3
        self.xtick_fontsize = 5.8
        self.ytick_fontsize = 6.0
        self.legend_fontsize = 7.5
        self.suptitle_fontsize = 10.5
        self.title = "Human and Macaque SFC Profiles"
        self.show_title = SHOW_TITLE


# =============================================================================
# Data Loading and Preprocessing
# =============================================================================
def apply_vector_rcparams(cfg: VisualConfig) -> None:
    """Set editable text and crisp vector styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": cfg.spine_linewidth,
            "xtick.major.width": cfg.spine_linewidth,
            "ytick.major.width": cfg.spine_linewidth,
            "xtick.major.size": cfg.tick_length,
            "ytick.major.size": cfg.tick_length,
        }
    )


def read_csv_robust(csv_path: Path) -> pd.DataFrame:
    """Read CSV using common text encodings."""
    last_error = None
    for encoding in ["utf-8-sig", "utf-8", "gb18030", "latin1"]:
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
    normalized = {normalize_key(col): col for col in df.columns}
    for candidate in candidates:
        key = normalize_key(candidate)
        if key in normalized:
            return normalized[key]
    raise ValueError(f"[{context}] Missing column; expected one of {candidates}, got {list(df.columns)}")


def normalize_tract_name(raw_name) -> str | None:
    """Map raw tract name to standard label."""
    if pd.isna(raw_name):
        return None
    name = str(raw_name).strip()
    return TRACT_ALIASES_CASEFOLD.get(name.casefold()) if name else None


def to_one_based_nodes(nodes: pd.Series) -> pd.Series:
    """Convert 0-based node indices (0..99) to 1-based (1..100)."""
    nodes = pd.to_numeric(nodes, errors="coerce")
    if nodes.notna().any() and nodes.min() == 0 and nodes.max() <= 99:
        nodes = nodes + 1
    return nodes


def filter_human_cohort(df: pd.DataFrame, cohort_mode: str) -> pd.DataFrame:
    """Filter human subjects by cohort mode."""
    mode = cohort_mode.strip().lower()
    unique_subs = set(df["Subject"].unique())

    if mode == "all":
        print(f"[Human cohort = all] Keeping {len(unique_subs)} subjects.")
        return df

    if mode == "hsph":
        out = df[df["Subject"].isin(HSPH_SUBJECT_IDS)].copy()
        print(f"[Human cohort = hsph] Keeping {out['Subject'].nunique()} subjects.")
        return out

    if mode == "hznu":
        # Exclude HSPH replication IDs when a combined CSV is supplied
        if len(unique_subs) > 18 and HSPH_SUBJECT_IDS.issubset(unique_subs):
            out = df[~df["Subject"].isin(HSPH_SUBJECT_IDS)].copy()
            print(f"[Human cohort = hznu] Keeping {out['Subject'].nunique()} HZNU subjects.")
            return out
        print(f"[Human cohort = hznu] Keeping all {len(unique_subs)} subjects.")
        return df

    raise ValueError(f"Unsupported HUMAN_COHORT_MODE: {cohort_mode!r}. Use 'hznu', 'hsph', or 'all'.")


def load_species_data(
    csv_path: Path, species: str, human_cohort_mode: str = HUMAN_COHORT_MODE
) -> pd.DataFrame:
    """Load and standardize tract-wise SFC profiles for one species."""
    df = read_csv_robust(csv_path)
    context = f"{species} AFQ"

    subject_col = detect_column(df, ["Subject", "subject", "subj", "Unnamed: 0"], context)
    tract_col = detect_column(df, ["Tract", "tract", "tractID"], context)
    node_col = detect_column(df, ["Node", "node", "nodeID"], context)
    sfc_col = detect_column(df, ["SFC", "sfc", "wmsfc"], context)

    out = pd.DataFrame(
        {
            "Species": species,
            "Subject": df[subject_col].astype(str).str.strip(),
            "Tract": df[tract_col].map(normalize_tract_name),
            "Node": to_one_based_nodes(df[node_col]),
            "SFC": pd.to_numeric(df[sfc_col], errors="coerce"),
        }
    )

    if species == "Human":
        out = filter_human_cohort(out, human_cohort_mode)
    else:
        print(f"[Macaque] Keeping {out['Subject'].nunique()} subjects.")

    out = out[out["Tract"].isin(TRACT_LAYOUT)].dropna(subset=["Node", "SFC"]).copy()
    out["Node"] = out["Node"].astype(int)
    return out


def load_data(
    human_csv_path: Path,
    macaque_csv_path: Path,
    human_cohort_mode: str = HUMAN_COHORT_MODE,
) -> pd.DataFrame:
    """Load and concatenate human and macaque SFC tables."""
    human_df = load_species_data(human_csv_path, "Human", human_cohort_mode)
    macaque_df = load_species_data(macaque_csv_path, "Macaque")
    return pd.concat([human_df, macaque_df], ignore_index=True)


# =============================================================================
# Plotting Functions
# =============================================================================
def draw_profile(ax: plt.Axes, tract_data: pd.DataFrame, color: list[float], cfg: VisualConfig) -> None:
    """Plot mean +/- 1 SD curves for each species."""
    for species in SPECIES_DRAW_ORDER:
        species_data = tract_data[tract_data["Species"] == species]
        if species_data.empty:
            continue

        summary = (
            species_data.groupby("Node", sort=True)["SFC"]
            .agg(mean="mean", std="std")
            .reset_index()
            .sort_values("Node")
        )
        std = summary["std"].fillna(0)

        ax.plot(
            summary["Node"],
            summary["mean"],
            color=color,
            linewidth=cfg.linewidth,
            alpha=cfg.alpha,
            linestyle=SPECIES_LINESTYLES[species],
        )
        ax.fill_between(
            summary["Node"],
            summary["mean"] - std,
            summary["mean"] + std,
            color=color,
            alpha=cfg.band_alpha,
        )


def style_axis(ax: plt.Axes, tract: str, col: int, cfg: VisualConfig) -> None:
    """Format subplot axes, ticks, and aspect ratio."""
    ax.set_facecolor("white")
    ax.set_title(tract.upper(), fontsize=cfg.title_fontsize, pad=4.5, color="black")
    ax.set_xlabel("Node", fontsize=cfg.axis_label_fontsize, labelpad=2.5)
    ax.set_xlim(cfg.xlim)
    ax.set_ylim(cfg.ylim)
    ax.xaxis.set_major_locator(plt.FixedLocator(cfg.xticks))

    # Show y-axis only on the leftmost column
    if col == 0:
        ax.set_ylabel("SFC", fontsize=cfg.axis_label_fontsize, labelpad=3.5)
        ax.yaxis.set_major_locator(plt.FixedLocator(cfg.yticks))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.tick_params(axis="y", which="major", labelsize=cfg.ytick_fontsize, pad=2.0)
    else:
        ax.set_ylabel("")
        ax.set_yticklabels([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(left=False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", which="major", labelsize=cfg.xtick_fontsize, pad=2.0)

    data_ratio = ax.get_data_ratio()
    if data_ratio > 0:
        ax.set_aspect(cfg.aspect_ratio / data_ratio)


def add_species_legend(fig: plt.Figure, cfg: VisualConfig) -> None:
    """Add shared species line-style legend centered above the grid."""
    legend_elements = [
        Line2D(
            [0],
            [0],
            color="black",
            lw=cfg.linewidth,
            linestyle=SPECIES_LINESTYLES[species],
            label=SPECIES_LEGEND_LABELS[species],
        )
        for species in SPECIES_DRAW_ORDER
    ]
    fig.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(cfg.grid_center_x, 0.920),
        frameon=False,
        ncol=2,
        fontsize=cfg.legend_fontsize,
        handlelength=2.2,
        columnspacing=1.8,
    )


def plot_tract_profiles(
    df: pd.DataFrame,
    tract_colors: dict[str, list[float]],
    output_svg_path: Path,
    save_png: bool = SAVE_PNG_PREVIEW,
) -> None:
    """Build and export the 2 x 9 tract-wise SFC figure."""
    cfg = VisualConfig()
    apply_vector_rcparams(cfg)

    fig, axes = plt.subplots(2, 9, figsize=cfg.figsize)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(
        left=cfg.left,
        right=cfg.right,
        top=cfg.top,
        bottom=cfg.bottom,
        hspace=cfg.hspace,
        wspace=cfg.wspace,
    )

    for tract, (row, col) in cfg.tract_layout.items():
        ax = axes[row, col]
        tract_data = df[df["Tract"] == tract]
        color = tract_colors.get(tract, [0.5, 0.5, 0.5])

        draw_profile(ax, tract_data, color=color, cfg=cfg)
        style_axis(ax, tract=tract, col=col, cfg=cfg)

    add_species_legend(fig, cfg)
    if cfg.show_title:
        fig.suptitle(
            cfg.title,
            fontsize=cfg.suptitle_fontsize,
            x=cfg.grid_center_x,
            y=0.975,
        )

    output_svg_path = Path(output_svg_path)
    output_svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_svg_path, format="svg")
    if save_png:
        fig.savefig(output_svg_path.with_suffix(".png"), dpi=PNG_DPI)
    plt.close(fig)
    print(f"[Saved] {output_svg_path} ({cfg.width_cm:.1f} cm x {cfg.height_cm:.1f} cm)")


# =============================================================================
# CLI Entry Point
# =============================================================================
def resolve_input_path(default_path: Path, fallback_name: str) -> Path:
    """Resolve input file from default path, working directory, or script folder."""
    if default_path.exists():
        return default_path
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        candidate = base / fallback_name
        if candidate.exists():
            return candidate
    return default_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 2 tract-wise WM-SFC profiles.")
    parser.add_argument("--human-csv", type=Path, default=None, help="Path to human AFQ CSV.")
    parser.add_argument("--macaque-csv", type=Path, default=None, help="Path to macaque AFQ CSV.")
    parser.add_argument("--output-svg", type=Path, default=None, help="Output SVG file path.")
    parser.add_argument(
        "--cohort",
        choices=["hznu", "hsph", "all"],
        default=HUMAN_COHORT_MODE,
        help="Human cohort selection (default: hznu).",
    )
    args = parser.parse_args()

    human_csv = args.human_csv or resolve_input_path(HUMAN_DATA_PATH, "Human_AFQ_Data.csv")
    macaque_csv = args.macaque_csv or resolve_input_path(MACAQUE_DATA_PATH, "Macaque_AFQ_Data.csv")
    output_svg = args.output_svg or OUTPUT_SVG_PATH

    df = load_data(human_csv, macaque_csv, human_cohort_mode=args.cohort)
    plot_tract_profiles(df, TRACT_COLORS, output_svg)


if __name__ == "__main__":
    main()
