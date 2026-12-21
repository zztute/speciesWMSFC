"""Plot Figure 3c: Leave-one-tract-out cosine similarity and subject bootstrap.

Computes leave-one-tract-out (LOTO) changes in cross-species cosine similarity
(Delta cos) with subject-level percentile bootstrap confidence intervals, and
exports dual-axis lollipop vector plots for the selected human cohort.

Written by Junrui Zhang, 2026
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd


# =============================================================================
# Paths and Key Parameters
# =============================================================================
HUMAN_DATA_PATH = Path("path/to/human_data/Human_AFQ_Data.csv")
MACAQUE_DATA_PATH = Path("path/to/macaque_data/Macaque_AFQ_Data.csv")
OUTPUT_DIR = Path("path/to/output/Figure3c")

# Human cohort to analyze: "HZNU" or "HSPH"
HUMAN_COHORT = "HZNU"

# Bootstrap parameters
N_BOOTSTRAP = 20000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95

# Core figure settings
FIG_WIDTH_CM = 12.0
FIG_HEIGHT_CM = 7.2
SHOW_TITLE = False
PNG_DPI = 600


# =============================================================================
# Tract Definitions and Styling Constants
# =============================================================================
CM_TO_INCH = 1.0 / 2.54
BATCH_SIZE = 256
HSPH_SUBJECT_IDS = {f"sub-{n:03d}" for n in range(11, 25)}

MARKER_SIZE_FILLED = 52.0
MARKER_SIZE_HOLLOW = 49.3
HOLLOW_EDGE_WIDTH = 1.9
STEM_WIDTH_FILLED = 1.7
STEM_WIDTH_HOLLOW = 1.3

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
# Data Loading and Bootstrap Statistics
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


def load_auc(
    csv_path: Path, species: str, human_cohort: str = HUMAN_COHORT
) -> tuple[pd.DataFrame, dict]:
    """Validate AFQ CSV and compute subject-level normalized WM-SFC AUC."""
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
    if data["subject"].isna().any() or data["tract_raw"].isna().any():
        raise ValueError(f"{csv_path.name}: missing subject or tract identifier.")

    data["subject"] = data["subject"].astype(str).str.strip()
    if data["subject"].eq("").any():
        raise ValueError(f"{csv_path.name}: blank subject identifier.")
    subjects = sorted(data["subject"].unique())

    data["tract"] = data["tract_raw"].astype(str).str.strip().str.casefold().map(TRACT_ALIASES)
    audit = {
        "input_rows": len(data),
        "excluded_tract_rows": data.loc[data["tract"].isna(), "tract_raw"].value_counts().to_dict(),
        "retained_rows": int(data["tract"].notna().sum()),
    }
    data = data.loc[data["tract"].notna()].copy()

    for col in ("node", "sfc"):
        numeric = pd.to_numeric(data[col], errors="coerce")
        if (data[col].notna() & numeric.isna()).any():
            raise ValueError(f"{csv_path.name}: non-numeric values in {col}.")
        data[col] = numeric

    first_node = 0 if species == "Human" else 1
    valid_node = (
        np.isfinite(data["node"])
        & data["node"].between(first_node, first_node + 99)
        & data["node"].eq(np.floor(data["node"]))
    )
    if not valid_node.all():
        raise ValueError(f"{csv_path.name}: expected integer 100-node indices starting at {first_node}.")
    if data.duplicated(["subject", "tract", "node"]).any():
        raise ValueError(f"{csv_path.name}: duplicate subject/tract/node rows.")

    audit["nonfinite_sfc_rows"] = int((~np.isfinite(data["sfc"])).sum())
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
            "n_rows": len(profile),
            "n_valid_nodes": len(valid),
            "first_valid_node": valid["node"].min(),
            "last_valid_node": valid["node"].max(),
        })

    if not rows:
        raise ValueError(f"{csv_path.name}: no recognized tracts.")

    index = pd.MultiIndex.from_product([subjects, TRACTS], names=["subject", "tract"])
    auc = pd.DataFrame(rows).set_index(["subject", "tract"]).reindex(index).reset_index()
    auc[["n_rows", "n_valid_nodes"]] = auc[["n_rows", "n_valid_nodes"]].fillna(0).astype(int)
    auc.insert(0, "species", species)

    if species == "Human":
        auc = select_human_cohort(auc, human_cohort)
    else:
        auc["cohort"] = "Macaque"
        print(f"[Macaque] Keeping {auc['subject'].nunique()} subjects.")

    audit["missing_auc_profiles"] = int(auc["normalized_sfc_auc"].isna().sum())
    return auc, audit


def available_mean(values: np.ndarray, axis: int) -> np.ndarray:
    """Compute nan-safe mean returning NaN where all values are missing."""
    counts = np.isfinite(values).sum(axis=axis)
    return np.divide(
        np.nansum(values, axis=axis),
        counts,
        out=np.full(counts.shape, np.nan, dtype=float),
        where=counts > 0,
    )


def cosine_similarity(human: np.ndarray, macaque: np.ndarray) -> np.ndarray:
    """Compute cosine similarity along the last axis."""
    denom = np.linalg.norm(human, axis=-1) * np.linalg.norm(macaque, axis=-1)
    numer = np.sum(human * macaque, axis=-1)
    res = np.divide(numer, denom, out=np.full(numer.shape, np.nan), where=denom > 0)
    return np.clip(res, -1.0, 1.0)


def leave_one_tract_out(human: np.ndarray, macaque: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute full cosine similarity and LOTO Delta cos for all 18 tracts."""
    full = cosine_similarity(human, macaque)
    omitted = [
        cosine_similarity(np.delete(human, i, axis=-1), np.delete(macaque, i, axis=-1))
        for i in range(len(TRACTS))
    ]
    delta = np.stack(omitted, axis=-1) - full[..., None]
    return full, delta


def run_bootstrap(
    human_mat: np.ndarray,
    macaque_mat: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """Resample whole subjects with replacement within each species."""
    streams = np.random.SeedSequence(seed).spawn(2)
    rng_m = np.random.default_rng(streams[0])
    rng_h = np.random.default_rng(streams[1])
    draws = np.empty((n_bootstrap, len(TRACTS)), dtype=float)

    completed = attempted = rejected = 0
    max_attempts = max(10_000, n_bootstrap * 100)

    while completed < n_bootstrap:
        batch = min(BATCH_SIZE, n_bootstrap - completed, max_attempts - attempted)
        if batch <= 0:
            raise RuntimeError("Exceeded maximum bootstrap attempts due to missing tract means.")

        idx_m = rng_m.integers(0, len(macaque_mat), size=(batch, len(macaque_mat)))
        idx_h = rng_h.integers(0, len(human_mat), size=(batch, len(human_mat)))
        mean_m = available_mean(macaque_mat[idx_m], axis=1)
        mean_h = available_mean(human_mat[idx_h], axis=1)

        valid = np.isfinite(mean_m).all(axis=1) & np.isfinite(mean_h).all(axis=1)
        _, deltas = leave_one_tract_out(mean_h, mean_m)
        valid &= np.isfinite(deltas).all(axis=1)

        accepted = int(valid.sum())
        draws[completed:completed + accepted] = deltas[valid]
        completed += accepted
        attempted += batch
        rejected += int((~valid).sum())

    return draws, {"attempted_draws": attempted, "accepted_draws": completed, "rejected_draws": rejected}


def summarize_statistics(
    cohort: str,
    human_mat: np.ndarray,
    macaque_mat: np.ndarray,
    draws: np.ndarray,
    confidence: float,
) -> pd.DataFrame:
    """Compute observed Delta cos, relative distance shifts, and percentile CIs."""
    human_mean = available_mean(human_mat, axis=0)
    macaque_mean = available_mean(macaque_mat, axis=0)
    full, observed = leave_one_tract_out(human_mean, macaque_mean)

    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(draws, [alpha, 1.0 - alpha], axis=0)
    base_cos = float(full)
    base_dist = 1.0 - base_cos
    rel_pct = observed / base_dist * 100.0 if base_dist > 0 else np.full_like(observed, np.nan)

    return pd.DataFrame({
        "cohort": cohort,
        "tract": TRACTS,
        "n_human_total": len(human_mat),
        "n_macaque_total": len(macaque_mat),
        "n_human_valid_auc": np.isfinite(human_mat).sum(axis=0),
        "n_macaque_valid_auc": np.isfinite(macaque_mat).sum(axis=0),
        "human_mean_normalized_auc": human_mean,
        "macaque_mean_normalized_auc": macaque_mean,
        "cosine_all_tracts": base_cos,
        "baseline_cosine_distance": base_dist,
        "cosine_without_tract": full + observed,
        "observed_delta_cosine": observed,
        "relative_change_cosine_distance_pct": rel_pct,
        "bootstrap_mean_delta_cosine": draws.mean(axis=0),
        "ci_lower": low,
        "ci_upper": high,
        "confidence_level": confidence,
        "n_bootstrap": len(draws),
        "ci_includes_zero": (low <= 0) & (high >= 0),
    })


# =============================================================================
# Plotting Functions
# =============================================================================
def plot_lollipop_figure(
    table: pd.DataFrame,
    cohort: str,
    output_dir: Path,
    stem: str,
    confidence: float,
) -> None:
    """Plot dual-axis LOTO lollipop figure (SVG, PDF, PNG)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    ordered = table.sort_values("observed_delta_cosine", ascending=False, kind="stable")
    order = ordered["tract"].tolist()
    current = ordered.set_index("tract")

    obs_values = current["observed_delta_cosine"].to_numpy(dtype=float)
    lower = min(0.0, float(obs_values.min()))
    upper = max(0.0, float(obs_values.max()))
    span = max(upper - lower, 1e-6)
    y_lo, y_hi = lower - span * 0.14, upper + span * 0.16
    base_dist = 1.0 - float(current["cosine_all_tracts"].iloc[0])

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_CM * CM_TO_INCH, FIG_HEIGHT_CM * CM_TO_INCH))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.axhline(0.0, color="#64748B", linewidth=0.75, linestyle="--", zorder=1)

    for pos, (tract, row) in enumerate(current.iterrows()):
        y_val = float(row["observed_delta_cosine"])
        col = TRACT_COLORS[tract]
        excludes_zero = not bool(row["ci_includes_zero"])

        ax.plot(
            [pos, pos], [0.0, y_val],
            color=col,
            linewidth=STEM_WIDTH_FILLED if excludes_zero else STEM_WIDTH_HOLLOW,
            alpha=0.95 if excludes_zero else 0.75,
            solid_capstyle="butt",
            zorder=2,
        )

        if excludes_zero:
            ax.scatter(pos, y_val, s=MARKER_SIZE_FILLED, facecolor=col, edgecolor=col, linewidths=0.8, zorder=4)
        else:
            ax.scatter(pos, y_val, s=MARKER_SIZE_HOLLOW, facecolor="white", edgecolor=col, linewidths=HOLLOW_EDGE_WIDTH, zorder=4)

    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_ylim(y_lo, y_hi)
    ax.yaxis.set_major_locator(MultipleLocator(0.002) if (y_hi - y_lo) <= 0.020 else MaxNLocator(nbins=7))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_ylabel(r"$\Delta\cos$ (without tract $-$ all tracts)", labelpad=4)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#222222")
    ax.spines["bottom"].set_color("#222222")
    ax.tick_params(axis="both", colors="#111111", pad=2.5)

    if SHOW_TITLE:
        ax.set_title(f"{cohort} humans-macaques", loc="left", pad=8, fontsize=8.8)

    # Secondary y-axis: relative shift in baseline cosine distance (%)
    ax_r = ax.twinx()
    r_lo, r_hi = y_lo / base_dist * 100.0, y_hi / base_dist * 100.0
    ax_r.set_ylim(r_lo, r_hi)
    ax_r.yaxis.set_major_locator(MultipleLocator(5) if (r_hi - r_lo) <= 45.0 else MaxNLocator(nbins=6, integer=True))
    ax_r.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0%" if abs(v) < 1e-9 else f"{v:+.0f}%"))
    ax_r.set_ylabel(r"Change in cosine distance, $\Delta\cos / (1 - C)$", labelpad=5, color="#334155")
    ax_r.tick_params(axis="y", colors="#334155", labelsize=7.2, pad=2.5)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.spines["bottom"].set_visible(False)
    ax_r.spines["right"].set_color("#64748B")
    ax_r.spines["right"].set_linewidth(0.75)

    legend_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none",
            markerfacecolor="#334155", markeredgecolor="#334155",
            markeredgewidth=0.8, markersize=6.0,
            label=f"{confidence:.0%} bootstrap CI excludes 0",
        ),
        Line2D(
            [0], [0], marker="o", linestyle="none",
            markerfacecolor="white", markeredgecolor="#334155",
            markeredgewidth=1.7, markersize=5.9,
            label=f"{confidence:.0%} bootstrap CI spans 0",
        ),
    ]
    ax.legend(
        handles=legend_handles, loc="upper right", frameon=True,
        facecolor="white", framealpha=0.92, edgecolor="#CBD5E1",
        fontsize=6.8, handletextpad=0.45, borderpad=0.45,
    )

    top_margin = 0.90 if SHOW_TITLE else 0.955
    fig.subplots_adjust(left=0.145, right=0.825, bottom=0.185, top=top_margin)

    for suffix in ("svg", "pdf", "png"):
        save_kwargs = {"dpi": PNG_DPI} if suffix == "png" else {}
        fig.savefig(output_dir / f"{stem}.{suffix}", **save_kwargs)
    plt.close(fig)


# =============================================================================
# CLI Entry Point
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Run LOTO bootstrap and plot Figure 3c.")
    parser.add_argument("--human-csv", type=Path, default=HUMAN_DATA_PATH, help="Path to human AFQ CSV.")
    parser.add_argument("--macaque-csv", type=Path, default=MACAQUE_DATA_PATH, help="Path to macaque AFQ CSV.")
    parser.add_argument("--cohort", choices=["HZNU", "HSPH"], default=HUMAN_COHORT, help="Human cohort to analyze.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP, help="Number of bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed.")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE_LEVEL, help="Confidence level.")
    args = parser.parse_args()

    if args.n_bootstrap < 2 or not 0 < args.confidence < 1 or args.seed < 0:
        parser.error("Require n-bootstrap >= 2, 0 < confidence < 1, and seed >= 0.")

    cohort = args.cohort.upper()
    human_df, human_audit = load_auc(args.human_csv, "Human", human_cohort=cohort)
    macaque_df, macaque_audit = load_auc(args.macaque_csv, "Macaque")

    human_piv = human_df.pivot(index="subject", columns="tract", values="normalized_sfc_auc").reindex(columns=TRACTS).sort_index()
    macaque_piv = macaque_df.pivot(index="subject", columns="tract", values="normalized_sfc_auc").reindex(columns=TRACTS).sort_index()

    if len(human_piv) < 2 or len(macaque_piv) < 2:
        raise ValueError("Both human and macaque cohorts require at least two subjects.")

    human_mat = human_piv.to_numpy(dtype=float)
    macaque_mat = macaque_piv.to_numpy(dtype=float)
    if np.any(np.isfinite(human_mat).sum(axis=0) == 0) or np.any(np.isfinite(macaque_mat).sum(axis=0) == 0):
        raise ValueError("One or more tracts have no valid AUC values.")

    print(f"[Run] Drawing {args.n_bootstrap:,} bootstrap samples for {cohort} vs Macaque...")
    draws, sampling_audit = run_bootstrap(human_mat, macaque_mat, args.n_bootstrap, args.seed)
    table = summarize_statistics(cohort, human_mat, macaque_mat, draws, args.confidence)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "Figure3c" if cohort == "HZNU" else "Figure3c_HSPH"

    auc = pd.concat([human_df, macaque_df], ignore_index=True)
    auc.to_csv(output_dir / f"subject_tract_auc_{cohort}.csv", index=False, encoding="utf-8-sig")
    table.to_csv(output_dir / f"{stem}_statistics.csv", index=False, encoding="utf-8-sig", float_format="%.12g")
    plot_lollipop_figure(table, cohort, output_dir, stem=stem, confidence=args.confidence)

    metadata = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": cohort,
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "confidence_level": args.confidence,
        "sampling": sampling_audit,
        "subjects": {cohort: human_piv.index.tolist(), "Macaque": macaque_piv.index.tolist()},
        "input_sha256": {
            "Human": hashlib.sha256(args.human_csv.read_bytes()).hexdigest(),
            "Macaque": hashlib.sha256(args.macaque_csv.read_bytes()).hexdigest(),
        },
        "input_audit": {"Human": human_audit, "Macaque": macaque_audit},
        "figure_dimensions_cm": [FIG_WIDTH_CM, FIG_HEIGHT_CM],
    }
    with (output_dir / f"{stem}_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"[Saved] {stem} outputs in {output_dir} ({sampling_audit})")


if __name__ == "__main__":
    main()
