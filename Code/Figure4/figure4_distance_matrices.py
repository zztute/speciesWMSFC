"""Plot Figure 4: Pairwise WM-SFC distance matrices and within- vs cross-species violins.

Computes individual-level pairwise |AUC_i - AUC_j| distance matrices across 18
homologous tracts with subject-label permutation testing and BH-FDR correction,
and exports a 2 x 4 multi-panel editable vector SVG for the 8 divergent tracts
in two layout variants (full heatmap and rotated lower-triangle heatmap).

Written by Junrui Zhang, 2026
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Use non-interactive backend for headless rendering
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FormatStrFormatter, MultipleLocator


# =============================================================================
# Paths and Key Parameters
# =============================================================================
HUMAN_DATA_PATH = Path("path/to/human_data/Human_AFQ_Data.csv")
MACAQUE_DATA_PATH = Path("path/to/macaque_data/Macaque_AFQ_Data.csv")
OUTPUT_DIR = Path("path/to/output/Figure4")

# Human cohort to analyze: "HZNU" or "HSPH"
HUMAN_COHORT = "HZNU"

# Layout variant to export: "both", "v1" (full matrix), or "v2" (rotated lower triangle)
PLOT_VERSION = "both"

# Permutation test parameters (18-tract BH-FDR correction)
N_PERM = 50000
PERM_SEED = 20260313

# Core figure and scaling settings
FIG_WIDTH_CM = 20.0
FIG_HEIGHT_V1_CM = 9.0
FIG_HEIGHT_V2_CM = 9.2
HEATMAP_VMAX_MODE = "per_tract"  # "per_tract" or "shared"
SHARED_VMAX = 0.20
SAVE_PNG_PREVIEW = True
PNG_DPI = 600


# =============================================================================
# Tract Definitions and Styling Constants
# =============================================================================
CM_TO_INCH = 1.0 / 2.54
HSPH_SUBJECT_IDS = {f"sub-{n:03d}" for n in range(11, 25)}

YLABEL_TEXT = "WM-SFC distance"
WITHIN_LABEL = "Within"
CROSS_LABEL = "Cross"

TRACTS_18 = [
    "AF_L", "AF_R", "ATR_L", "ATR_R", "CC_L", "CC_R", "CST_L", "CST_R",
    "FcMa", "FcMi", "IFOF_L", "IFOF_R", "ILF_L", "ILF_R", "SLF_L", "SLF_R",
    "UNC_L", "UNC_R",
]

# 2 rows x 4 columns panel grid: (tract, row, col, panel_letter)
FIG4_GRID_2X4 = [
    ("AF_L",  0, 0, "a"),
    ("AF_R",  0, 1, None),
    ("ATR_L", 0, 2, "b"),
    ("ATR_R", 0, 3, None),
    ("SLF_L", 1, 0, "c"),
    ("SLF_R", 1, 1, None),
    ("FcMi",  1, 2, "d"),
    ("UNC_R", 1, 3, "e"),
]

TRACT_COLORS = {
    "AF_L": (0.035, 0.710, 0.796),
    "AF_R": (0.518, 0.855, 0.898),
    "ATR_L": (0.282, 0.561, 0.765),
    "ATR_R": (0.641, 0.780, 0.882),
    "CC_L": (0.188, 0.627, 0.196),
    "CC_R": (0.594, 0.814, 0.598),
    "CST_L": (1.000, 0.431, 0.004),
    "CST_R": (1.000, 0.716, 0.502),
    "IFOF_L": (0.510, 0.306, 0.702),
    "IFOF_R": (0.755, 0.653, 0.851),
    "ILF_L": (0.541, 0.337, 0.294),
    "ILF_R": (0.771, 0.669, 0.647),
    "SLF_L": (0.878, 0.400, 0.725),
    "SLF_R": (0.939, 0.700, 0.863),
    "UNC_L": (0.671, 0.678, 0.004),
    "UNC_R": (0.835, 0.839, 0.502),
    "FcMi": (0.604, 0.118, 0.125),
    "FcMa": (0.827, 0.153, 0.153),
}

TRACT_ALIASES = {t.casefold(): t for t in TRACTS_18}
TRACT_ALIASES.update({
    "cbd_l": "CC_L", "cbd_r": "CC_R",
    "fma": "FcMa", "fmi": "FcMi",
    "ifo_l": "IFOF_L", "ifo_r": "IFOF_R",
    "uf_l": "UNC_L", "uf_r": "UNC_R",
})


# =============================================================================
# Data Loading and Permutation Statistics
# =============================================================================
def read_csv_robust(csv_path: Path) -> pd.DataFrame:
    """Read CSV using common text encodings."""
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin1"):
        try:
            return pd.read_csv(csv_path, encoding=enc)
        except Exception as exc:
            last_err = exc
    raise ValueError(f"Unable to read CSV {csv_path}: {last_err}")


def normalize_key(text: str) -> str:
    """Strip non-alphanumeric characters for column matching."""
    return re.sub(r"[^a-z0-9]+", "", str(text).strip().lower())


def detect_column(df: pd.DataFrame, candidates: list[str], ctx: str) -> str:
    """Match the first available column name from candidates."""
    lookup = {normalize_key(c): c for c in df.columns}
    for cand in candidates:
        k = normalize_key(cand)
        if k in lookup:
            return lookup[k]
    raise ValueError(f"[{ctx}] Missing column; expected one of {candidates}, got {list(df.columns)}")


def select_human_cohort(df: pd.DataFrame, target_cohort: str) -> pd.DataFrame:
    """Filter human subjects for the requested cohort ("HZNU" or "HSPH")."""
    cohort = target_cohort.strip().upper()
    if cohort not in {"HZNU", "HSPH"}:
        raise ValueError(f"Unsupported HUMAN_COHORT: {target_cohort!r}. Use 'HZNU' or 'HSPH'.")

    subs = set(df["Subject"].unique())
    is_combined = len(subs) > 18 and HSPH_SUBJECT_IDS.issubset(subs)

    if is_combined:
        mask = df["Subject"].isin(HSPH_SUBJECT_IDS)
        selected = df.loc[mask if cohort == "HSPH" else ~mask].copy()
    else:
        # Standalone single-cohort CSV: keep all subjects
        selected = df.copy()

    print(f"[Human cohort = {cohort}] Keeping {selected['Subject'].nunique()} subjects.")
    return selected


def load_subject_auc_matrix(
    csv_path: Path, species: str, human_cohort: str = HUMAN_COHORT
) -> pd.DataFrame:
    """Compute subject x 18-tract normalized WM-SFC AUC matrix."""
    df = read_csv_robust(csv_path)
    ctx = f"{species} AFQ"
    sub_col = detect_column(df, ["Subject", "subject", "subj"], ctx)
    tract_col = detect_column(df, ["Tract", "tract", "tractID"], ctx)
    node_col = detect_column(df, ["Node", "node", "nodeID"], ctx)
    sfc_col = detect_column(df, ["SFC", "sfc", "wmsfc"], ctx)

    work = pd.DataFrame({
        "Subject": df[sub_col].astype(str).str.strip(),
        "Tract": df[tract_col].astype(str).str.strip().str.casefold().map(TRACT_ALIASES),
        "Node": pd.to_numeric(df[node_col], errors="coerce"),
        "SFC": pd.to_numeric(df[sfc_col], errors="coerce"),
    })
    work = work[work["Tract"].isin(TRACTS_18)].copy()

    if species == "Human":
        work = select_human_cohort(work, human_cohort)
    else:
        print(f"[Macaque] Keeping {work['Subject'].nunique()} subjects.")

    node_min = float(work["Node"].min())
    records: dict[str, dict[str, float]] = {}
    for (sub, tract), grp in work.groupby(["Subject", "Tract"], sort=True):
        gs = grp.sort_values("Node")
        x = (gs["Node"].to_numpy(dtype=float) - node_min) / 99.0
        y = gs["SFC"].to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 2:
            xv, yv = x[ok], y[ok]
            auc_val = float(np.sum(np.diff(xv) * (yv[:-1] + yv[1:]) * 0.5))
        else:
            auc_val = np.nan
        records.setdefault(sub, {})[tract] = auc_val

    return pd.DataFrame.from_dict(records, orient="index").reindex(columns=TRACTS_18).sort_index()


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def p_to_stars(q: float) -> str:
    """Convert FDR q-value to significance stars."""
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return "ns"


def compute_all_tract_distances(
    human_auc: pd.DataFrame,
    macaque_auc: pd.DataFrame,
    n_perm: int = N_PERM,
    seed: int = PERM_SEED,
) -> tuple[dict[str, dict], pd.DataFrame]:
    """Compute pairwise distance matrices and 18-tract permutation FDR statistics."""
    rng = np.random.default_rng(seed)
    tract_info: dict[str, dict] = {}
    stat_rows = []
    p_list = []

    for tract in TRACTS_18:
        hv = human_auc[tract].dropna().to_numpy(dtype=float)
        mv = macaque_auc[tract].dropna().to_numpy(dtype=float)
        nh, nm = hv.size, mv.size
        n = nh + nm
        all_v = np.concatenate([hv, mv])
        D = np.abs(all_v[:, None] - all_v[None, :])

        hh_pairs = D[:nh, :nh][np.triu_indices(nh, k=1)]
        mm_pairs = D[nh:, nh:][np.triu_indices(nm, k=1)]
        within_pairs = np.concatenate([hh_pairs, mm_pairs])
        cross_pairs = D[:nh, nh:].ravel()

        # Equal-weighted within-species mean vs cross-species mean
        tot = float(D.sum())
        n_hh, n_mm, n_hm = nh * (nh - 1), nm * (nm - 1), 2 * nh * nm

        m0 = np.zeros((1, n), dtype=float)
        m0[0, :nh] = 1.0
        m1 = 1.0 - m0
        hh_s = float(np.einsum("bi,ij,bj->b", m0, D, m0)[0])
        mm_s = float(np.einsum("bi,ij,bj->b", m1, D, m1)[0])
        hm_s = tot - hh_s - mm_s
        obs_within = 0.5 * (hh_s / n_hh + mm_s / n_mm)
        obs_cross = hm_s / n_hm
        obs_diff = obs_cross - obs_within

        ge = 0
        for start in range(0, n_perm, 5000):
            b = min(5000, n_perm - start)
            keys = rng.random((b, n))
            idx_h = np.argpartition(keys, nh - 1, axis=1)[:, :nh]
            pm = np.zeros((b, n), dtype=float)
            pm[np.arange(b)[:, None], idx_h] = 1.0
            mm = 1.0 - pm
            hhs = np.einsum("bi,ij,bj->b", pm, D, pm)
            mms = np.einsum("bi,ij,bj->b", mm, D, mm)
            hms = tot - hhs - mms
            pdiff = (hms / n_hm) - 0.5 * (hhs / n_hh + mms / n_mm)
            ge += int(np.sum(pdiff >= obs_diff - 1e-12))
        p_perm = (ge + 1.0) / (n_perm + 1.0)
        p_list.append(p_perm)

        tract_info[tract] = {
            "D": D,
            "nh": nh,
            "nm": nm,
            "within": within_pairs,
            "cross": cross_pairs,
            "within_mean_eq": obs_within,
            "cross_mean": obs_cross,
            "p_perm": p_perm,
        }
        stat_rows.append({
            "tract": tract,
            "n_human": nh,
            "n_macaque": nm,
            "within_mean_eq": obs_within,
            "within_mean_pooled": float(within_pairs.mean()),
            "cross_mean": obs_cross,
            "diff_cross_minus_within": obs_diff,
            "max_distance": float(D.max()),
            "p_perm": p_perm,
        })

    q_vals = bh_fdr(np.asarray(p_list, dtype=float))
    for i, tract in enumerate(TRACTS_18):
        tract_info[tract]["p_fdr"] = float(q_vals[i])
        stat_rows[i]["p_fdr"] = float(q_vals[i])
        stat_rows[i]["sig_fdr"] = p_to_stars(float(q_vals[i]))

    return tract_info, pd.DataFrame(stat_rows)


# =============================================================================
# Styling and Color Helpers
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
        "font.size": 6.5,
        "axes.labelsize": 6.4,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "axes.linewidth": 0.60,
        "xtick.major.width": 0.60,
        "ytick.major.width": 0.60,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_tract_cmap(tract: str) -> LinearSegmentedColormap:
    """Build sequential white-to-tract-color colormap."""
    return LinearSegmentedColormap.from_list(f"cmap_{tract}", [(1.0, 1.0, 1.0), TRACT_COLORS[tract]], N=256)


def darken_rgb(rgb: tuple[float, float, float], factor: float = 0.72) -> tuple[float, float, float]:
    """Scale RGB tuple to produce darker border color."""
    return tuple(max(0.0, min(1.0, c * factor)) for c in rgb)


def compute_clean_vmax(D: np.ndarray) -> tuple[float, list[float]]:
    """Compute colorbar upper bound and 3 tidy tick positions."""
    if HEATMAP_VMAX_MODE == "shared":
        vmax = float(SHARED_VMAX)
    else:
        vmax = max(float(np.ceil(float(np.nanmax(D)) / 0.02) * 0.02), 0.10)
    return vmax, [0.0, round(vmax / 2.0, 3), vmax]


def enforce_svg_arial_font(svg_path: Path) -> None:
    """Normalize generic SVG font families to explicit Arial."""
    txt = svg_path.read_text(encoding="utf-8")
    txt = txt.replace("'sans-serif'", "'Arial'").replace("'DejaVu Sans'", "'Arial'")
    svg_path.write_text(txt, encoding="utf-8")


# =============================================================================
# Panel Plotting Functions
# =============================================================================
def draw_slender_violin(ax: plt.Axes, tract: str, info: dict, y_side: str = "left") -> None:
    """Draw slender within- vs cross-species violin plot with internal boxplot."""
    ax.set_facecolor("white")
    within, cross = info["within"], info["cross"]
    panel_color = TRACT_COLORS[tract]
    edge_col = darken_rgb(panel_color, 0.72)
    positions = [0.0, 1.0]

    parts = ax.violinplot(
        [within, cross],
        positions=positions,
        widths=0.54,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        bw_method="scott",
    )
    for body in parts["bodies"]:
        body.set_facecolor(panel_color)
        body.set_edgecolor(edge_col)
        body.set_linewidth(0.50)
        body.set_alpha(0.96)

    # White internal boxplot (10th-90th percentile whiskers)
    for pos, vals in zip(positions, [within, cross]):
        bp = ax.boxplot(
            [vals],
            positions=[pos],
            widths=0.14,
            patch_artist=True,
            showfliers=False,
            whis=(10, 90),
            manage_ticks=False,
            zorder=5,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("white")
            patch.set_edgecolor("#5A5A5A")
            patch.set_linewidth(0.65)
        for median in bp["medians"]:
            median.set_color("#222222")
            median.set_linewidth(0.85)
        for whisker in bp["whiskers"]:
            whisker.set_color("#5A5A5A")
            whisker.set_linewidth(0.60)
        for cap in bp["caps"]:
            cap.set_color("#5A5A5A")
            cap.set_linewidth(0.60)

    y_data_max = max(float(within.max()), float(cross.max()))
    tick_step = 0.05
    y_top = float(np.ceil((y_data_max * 1.24) / tick_step) * tick_step)
    if y_top - y_data_max < 0.024:
        y_top += tick_step

    stars = p_to_stars(info["p_fdr"])
    if stars != "ns":
        bracket_y = y_data_max + 0.060 * y_top
        tick_h = 0.025 * y_top
        ax.plot(
            [positions[0], positions[0], positions[1], positions[1]],
            [bracket_y - tick_h, bracket_y, bracket_y, bracket_y - tick_h],
            color="#333333",
            linewidth=0.60,
            clip_on=False,
            zorder=6,
        )
        ax.text(
            0.5 * (positions[0] + positions[1]),
            bracket_y + 0.008 * y_top,
            stars,
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#111111",
            zorder=7,
        )

    ax.set_xlim(-0.34, 1.34)
    ax.set_ylim(0.0, y_top)
    ax.set_xticks(positions)
    ax.set_xticklabels([WITHIN_LABEL, CROSS_LABEL], fontsize=6.0)
    ax.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="x", labelsize=6.0, pad=1.8, colors="#111111")

    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_color("#333333")
    ax.spines["bottom"].set_linewidth(0.60)

    if y_side == "right":
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(True)
        ax.spines["right"].set_color("#333333")
        ax.spines["right"].set_linewidth(0.60)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.tick_params(
            axis="y", which="major", left=False, right=True,
            labelleft=False, labelright=True, labelsize=6.0, pad=1.6, colors="#111111",
        )
        ax.set_ylabel(YLABEL_TEXT, fontsize=6.2, labelpad=7.5, rotation=270, va="center", color="#111111")
    else:
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color("#333333")
        ax.spines["left"].set_linewidth(0.60)
        ax.yaxis.tick_left()
        ax.yaxis.set_label_position("left")
        ax.tick_params(
            axis="y", which="major", left=True, right=False,
            labelleft=True, labelright=False, labelsize=6.0, pad=1.6, colors="#111111",
        )
        ax.set_ylabel(YLABEL_TEXT, fontsize=6.2, labelpad=2.2, color="#111111")


def draw_v1_full_heatmap(ax: plt.Axes, cax: plt.Axes, tract: str, info: dict) -> None:
    """Draw full symmetric distance matrix with horizontal colorbar below."""
    D, nh, nm = info["D"], info["nh"], info["nm"]
    cmap = make_tract_cmap(tract)
    vmax, cb_ticks = compute_clean_vmax(D)
    norm = Normalize(vmin=0.0, vmax=vmax)

    ax.imshow(D, cmap=cmap, norm=norm, origin="upper", interpolation="nearest", aspect="equal")

    # Species boundary lines
    sep = nh - 0.5
    ax.axhline(sep, color="white", linewidth=0.95, zorder=3)
    ax.axvline(sep, color="white", linewidth=0.95, zorder=3)
    ax.axhline(sep, color="#475569", linewidth=0.45, linestyle="--", zorder=4)
    ax.axvline(sep, color="#475569", linewidth=0.45, linestyle="--", zorder=4)

    h_mid, m_mid = (nh - 1) / 2.0, nh + (nm - 1) / 2.0
    ax.set_xticks([h_mid, m_mid])
    ax.set_xticklabels(["Human", "Mac."], fontsize=6.0)
    ax.set_yticks([h_mid, m_mid])
    ax.set_yticklabels(["Human", "Mac."], fontsize=6.0, rotation=90, va="center")
    ax.tick_params(axis="both", length=0, pad=1.8, colors="#111111")

    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#475569")
        sp.set_linewidth(0.55)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = plt.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks(cb_ticks)
    cb.ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    cb.ax.tick_params(labelsize=6.0, length=1.8, width=0.50, pad=1.4, colors="#111111")
    cb.outline.set_linewidth(0.50)
    cb.outline.set_edgecolor("#475569")


def draw_v2_rotated_lowertri_heatmap(ax: plt.Axes, cax: plt.Axes, tract: str, info: dict) -> None:
    """Draw 45-deg clockwise rotated lower-triangle distance matrix with vertical colorbar."""
    D, nh, nm = info["D"], info["nh"], info["nm"]
    n = nh + nm
    cmap = make_tract_cmap(tract)
    vmax, cb_ticks = compute_clean_vmax(D)
    norm = Normalize(vmin=0.0, vmax=vmax)
    inv_s2 = 1.0 / np.sqrt(2.0)

    def rot_pt(i_val: float, j_val: float) -> tuple[float, float]:
        # Map main diagonal (i = j) vertically along x' = 0
        return (j_val - i_val) * inv_s2, -(i_val + j_val) * inv_s2

    polys, vals = [], []
    for i in range(n):
        for j in range(i + 1):
            if i == j:
                polys.append([rot_pt(i, j), rot_pt(i + 1, j), rot_pt(i + 1, j + 1)])
            else:
                polys.append([rot_pt(i, j), rot_pt(i + 1, j), rot_pt(i + 1, j + 1), rot_pt(i, j + 1)])
            vals.append(D[i, j])

    pc = PolyCollection(polys, cmap=cmap, norm=norm, edgecolors="none", antialiased=False, zorder=2)
    pc.set_array(np.asarray(vals, dtype=float))
    ax.add_collection(pc)

    # Outer right-triangle frame and internal species dividers
    v_top, v_left, v_bot = rot_pt(0, 0), rot_pt(n, 0), rot_pt(n, n)
    ax.plot(
        [v_top[0], v_left[0], v_bot[0], v_top[0]],
        [v_top[1], v_left[1], v_bot[1], v_top[1]],
        color="#475569", linewidth=0.60, zorder=5,
    )

    p_diag_sep, p_ul_sep, p_ll_sep = rot_pt(nh, nh), rot_pt(nh, 0), rot_pt(n, nh)
    for p_end in (p_ul_sep, p_ll_sep):
        ax.plot([p_diag_sep[0], p_end[0]], [p_diag_sep[1], p_end[1]], color="white", lw=0.95, zorder=4)
        ax.plot([p_diag_sep[0], p_end[0]], [p_diag_sep[1], p_end[1]], color="#475569", lw=0.45, ls="--", zorder=5)

    # Slanted species bars and labels along upper-left and lower-left edges
    tri_w = n * inv_s2
    n_ul, n_ll = np.array([-inv_s2, inv_s2]), np.array([-inv_s2, -inv_s2])
    bar_off, bar_thk, lbl_off = 0.042 * tri_w, 0.042 * tri_w, 0.108 * tri_w

    def draw_slanted_bar(p0: tuple[float, float], p1: tuple[float, float], normal: np.ndarray, color: str) -> None:
        a, b = np.array(p0) + normal * bar_off, np.array(p1) + normal * bar_off
        c, d = np.array(p1) + normal * (bar_off + bar_thk), np.array(p0) + normal * (bar_off + bar_thk)
        ax.fill([a[0], b[0], c[0], d[0]], [a[1], b[1], c[1], d[1]], facecolor=color, edgecolor="none", zorder=4, clip_on=False)

    draw_slanted_bar(v_top, p_ul_sep, n_ul, "#334155")
    draw_slanted_bar(p_ul_sep, v_left, n_ul, "#94A3B8")
    ul_h = 0.5 * (np.array(v_top) + np.array(p_ul_sep)) + n_ul * lbl_off
    ul_m = 0.5 * (np.array(p_ul_sep) + np.array(v_left)) + n_ul * lbl_off
    ax.text(ul_h[0], ul_h[1], "Human", rotation=45, ha="center", va="bottom", fontsize=6.0, color="#111111", rotation_mode="anchor", clip_on=False)
    ax.text(ul_m[0], ul_m[1], "Mac.", rotation=45, ha="center", va="bottom", fontsize=6.0, color="#475569", rotation_mode="anchor", clip_on=False)

    draw_slanted_bar(v_left, p_ll_sep, n_ll, "#334155")
    draw_slanted_bar(p_ll_sep, v_bot, n_ll, "#94A3B8")
    ll_h = 0.5 * (np.array(v_left) + np.array(p_ll_sep)) + n_ll * lbl_off
    ll_m = 0.5 * (np.array(p_ll_sep) + np.array(v_bot)) + n_ll * lbl_off
    ax.text(ll_h[0], ll_h[1], "Human", rotation=-45, ha="center", va="top", fontsize=6.0, color="#111111", rotation_mode="anchor", clip_on=False)
    ax.text(ll_m[0], ll_m[1], "Mac.", rotation=-45, ha="center", va="top", fontsize=6.0, color="#475569", rotation_mode="anchor", clip_on=False)

    ax.set_xlim(v_left[0] - 0.24 * tri_w, 0.02 * tri_w)
    ax.set_ylim(v_bot[1] - 0.02 * n * np.sqrt(2.0), v_top[1] + 0.02 * n * np.sqrt(2.0))
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = plt.colorbar(sm, cax=cax, orientation="vertical")
    cb.set_ticks(cb_ticks)
    cb.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    cb.ax.tick_params(labelsize=6.0, length=1.8, width=0.50, pad=1.4, colors="#111111")
    cb.outline.set_linewidth(0.50)
    cb.outline.set_edgecolor("#475569")


# =============================================================================
# Figure Assembly
# =============================================================================
def build_figure4(tract_info: dict[str, dict], version: str, output_svg_path: Path) -> None:
    """Assemble 2 x 4 panels onto a fixed-width editable Arial SVG canvas."""
    apply_rcparams()

    fig_w_cm = FIG_WIDTH_CM
    fig_h_cm = FIG_HEIGHT_V1_CM if version == "v1" else FIG_HEIGHT_V2_CM
    fig = plt.figure(figsize=(fig_w_cm * CM_TO_INCH, fig_h_cm * CM_TO_INCH))
    fig.patch.set_facecolor("white")

    top_margin, bottom_margin, row_gap = 0.68, 0.44, 0.94
    row_h = (fig_h_cm - top_margin - bottom_margin - row_gap) / 2.0

    if version == "v1":
        col_starts, col_w = [0.22, 5.08, 10.22, 15.08], 4.58
    else:
        col_starts, col_w = [0.16, 5.04, 10.16, 15.04], 4.64

    for tract, r_idx, c_idx, panel_letter in FIG4_GRID_2X4:
        info = tract_info[tract]
        rgb = TRACT_COLORS[tract]
        x0 = col_starts[c_idx]
        y_row_top = fig_h_cm - top_margin - r_idx * (row_h + row_gap)

        if panel_letter is not None:
            fig.text(
                max(0.08, x0 - 0.12) / fig_w_cm,
                (y_row_top + 0.18) / fig_h_cm,
                panel_letter,
                fontsize=9.2, fontweight="bold", ha="left", va="bottom", color="#111111",
            )

        if version == "v1":
            hm_side, hm_x = 1.94, x0 + 0.28
            hm_y = y_row_top - hm_side
            ax_hm = fig.add_axes([hm_x / fig_w_cm, hm_y / fig_h_cm, hm_side / fig_w_cm, hm_side / fig_h_cm])
            ax_cb = fig.add_axes([hm_x / fig_w_cm, (hm_y - 0.56) / fig_h_cm, hm_side / fig_w_cm, 0.15 / fig_h_cm])
            draw_v1_full_heatmap(ax_hm, ax_cb, tract, info)

            v_h, v_x = 2.86, hm_x + hm_side + 1.18
            v_w = (x0 + col_w) - v_x
            ax_v = fig.add_axes([v_x / fig_w_cm, (y_row_top - v_h) / fig_h_cm, v_w / fig_w_cm, v_h / fig_h_cm])
            draw_slender_violin(ax_v, tract, info, y_side="left")

            header_cx = 0.5 * (hm_x + v_x + v_w)
        else:
            hm_h, hm_w, hm_x = 2.94, 1.84, x0
            hm_y = y_row_top - hm_h - 0.04
            ax_hm = fig.add_axes([hm_x / fig_w_cm, hm_y / fig_h_cm, hm_w / fig_w_cm, hm_h / fig_h_cm])

            cb_w, cb_h = 0.12, hm_h * 0.80
            cb_x, cb_y = hm_x + hm_w + 0.04, hm_y + 0.5 * (hm_h - cb_h)
            ax_cb = fig.add_axes([cb_x / fig_w_cm, cb_y / fig_h_cm, cb_w / fig_w_cm, cb_h / fig_h_cm])
            draw_v2_rotated_lowertri_heatmap(ax_hm, ax_cb, tract, info)

            v_h, v_w, v_x = 2.98, 1.14, cb_x + cb_w + 0.68
            ax_v = fig.add_axes([v_x / fig_w_cm, (y_row_top - v_h - 0.02) / fig_h_cm, v_w / fig_w_cm, v_h / fig_h_cm])
            draw_slender_violin(ax_v, tract, info, y_side="right")

            header_cx = 0.5 * (hm_x + 0.35 + v_x + v_w + 0.45)

        # Tract header label and color accent bar
        fig.text(
            header_cx / fig_w_cm, (y_row_top + 0.22) / fig_h_cm,
            tract, fontsize=7.6, fontweight="bold", ha="center", va="bottom", color="#111111",
        )
        bar_w = 0.88
        ax_bar = fig.add_axes([
            (header_cx - bar_w * 0.5) / fig_w_cm, (y_row_top + 0.12) / fig_h_cm,
            bar_w / fig_w_cm, 0.050 / fig_h_cm,
        ])
        ax_bar.set_facecolor(rgb)
        ax_bar.set_xticks([])
        ax_bar.set_yticks([])
        for sp in ax_bar.spines.values():
            sp.set_visible(False)

    output_svg_path = Path(output_svg_path)
    output_svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_svg_path, format="svg")
    enforce_svg_arial_font(output_svg_path)
    if SAVE_PNG_PREVIEW:
        fig.savefig(output_svg_path.with_suffix(".png"), dpi=PNG_DPI)
    plt.close(fig)
    print(f"[Saved {version}] {output_svg_path} ({fig_w_cm:.1f} cm x {fig_h_cm:.1f} cm)")


# =============================================================================
# CLI Entry Point
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 4 pairwise distance matrices and violins.")
    parser.add_argument("--human-csv", type=Path, default=HUMAN_DATA_PATH, help="Path to human AFQ CSV.")
    parser.add_argument("--macaque-csv", type=Path, default=MACAQUE_DATA_PATH, help="Path to macaque AFQ CSV.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--cohort", choices=["HZNU", "HSPH"], default=HUMAN_COHORT, help="Human cohort to analyze.")
    parser.add_argument("--version", choices=["both", "v1", "v2"], default=PLOT_VERSION, help="Figure layout variant.")
    parser.add_argument("--n-perm", type=int, default=N_PERM, help="Number of label permutations.")
    args = parser.parse_args()

    cohort = args.cohort.upper()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    h_auc = load_subject_auc_matrix(args.human_csv, "Human", cohort)
    m_auc = load_subject_auc_matrix(args.macaque_csv, "Macaque", cohort)
    tract_info, stats_df = compute_all_tract_distances(h_auc, m_auc, n_perm=args.n_perm, seed=PERM_SEED)

    stem_tag = "" if cohort == "HZNU" else f"_{cohort}"
    stats_path = out_dir / f"Figure4_distance_stats{stem_tag}.csv"
    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")
    print(f"[Saved stats] {stats_path}")

    versions = ("v1", "v2") if args.version == "both" else (args.version,)
    for ver in versions:
        suffix = "v1_full_heatmap" if ver == "v1" else "v2_rotated_lowertri"
        build_figure4(tract_info, version=ver, output_svg_path=out_dir / f"Figure4_{suffix}{stem_tag}.svg")


if __name__ == "__main__":
    main()
