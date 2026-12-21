"""Figure 6 (Step 1): Cross-species WM-SFC difference, PLS1, and cell-type enrichment.

Computes tract-wise signed WM-SFC AUC differences (Human - Macaque) across 18
homologous tracts, aligns tract-level AHBA gene expression (from a precomputed
CSV or via abagen), fits PLS1 with full-refit tract-label permutation testing
and bootstrap gene stability analysis, and runs hypergeometric cell-type
enrichment on top positive and negative PLS1 genes.

Written by Junrui Zhang, 2026
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, norm, pearsonr
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score


# =============================================================================
# Paths and Key Parameters
# =============================================================================
HUMAN_DATA_PATH = Path("path/to/human_data/Human_AFQ_Data.csv")
MACAQUE_DATA_PATH = Path("path/to/macaque_data/Macaque_AFQ_Data.csv")
EXPRESSION_MATRIX_PATH = Path("path/to/ahba_data/expression_matrix.csv")
CELLTYPE_CSV_PATH = Path("path/to/gene_sets/celltypes_PSP.csv")
OUTPUT_DIR = Path("path/to/output/Figure6")

# Optional AHBA extraction inputs (used only if EXPRESSION_MATRIX_PATH does not exist)
TRACT_ATLAS_NII: Path | None = None
TRACT_LABELS_CSV: Path | None = None

# Human cohort selection: "HZNU" or "HSPH"
HUMAN_COHORT = "HZNU"

# PLS1 permutation, bootstrap, and gene-selection parameters
N_COMPONENTS = 5
N_PERMUTATIONS = 10000
N_BOOTSTRAPS = 1000
PERM_SEED = 0
BOOTSTRAP_SEED = 42
TOP_GENE_COUNT = 1000
GENE_Q_THRESHOLD: float | None = 0.05
SELECTION_WEIGHT_COL = "unstandardized_weight"
PLOT_WEIGHT_COL = "weight_zscore"


# =============================================================================
# Tract Harmonization Constants
# =============================================================================
HSPH_SUBJECT_IDS = {f"sub-{n:03d}" for n in range(11, 25)}

TRACTS_18 = [
    "AF_L", "AF_R", "ATR_L", "ATR_R", "CC_L", "CC_R", "CST_L", "CST_R",
    "FcMa", "FcMi", "IFOF_L", "IFOF_R", "ILF_L", "ILF_R", "SLF_L", "SLF_R",
    "UNC_L", "UNC_R",
]

TRACT_ALIASES = {t.casefold(): t for t in TRACTS_18}
TRACT_ALIASES.update({
    "cbd_l": "CC_L", "cbd_r": "CC_R",
    "fma": "FcMa", "fmi": "FcMi",
    "ifo_l": "IFOF_L", "ifo_r": "IFOF_R",
    "uf_l": "UNC_L", "uf_r": "UNC_R",
    "left arcuate": "AF_L", "right arcuate": "AF_R",
    "left anterior thalamic": "ATR_L", "right anterior thalamic": "ATR_R",
    "left cingulum cingulate": "CC_L", "right cingulum cingulate": "CC_R",
    "left corticospinal": "CST_L", "right corticospinal": "CST_R",
    "forceps major": "FcMa", "forceps minor": "FcMi",
    "left inferior fronto-occipital": "IFOF_L", "right inferior fronto-occipital": "IFOF_R",
    "left inferior longitudinal": "ILF_L", "right inferior longitudinal": "ILF_R",
    "left superior longitudinal": "SLF_L", "right superior longitudinal": "SLF_R",
    "left uncinate": "UNC_L", "right uncinate": "UNC_R",
})


# =============================================================================
# 1. SFC Difference Calculation
# =============================================================================
def read_csv_robust(csv_path: Path) -> pd.DataFrame:
    """Read CSV using common text encodings."""
    last_err: Exception | None = None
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


def normalize_tract_name(raw_name: object) -> str | None:
    """Map raw tract label to canonical 18-tract ID."""
    if pd.isna(raw_name):
        return None
    name = str(raw_name).strip()
    return TRACT_ALIASES.get(name.casefold()) if name else None


def select_human_cohort(df: pd.DataFrame, target_cohort: str) -> pd.DataFrame:
    """Filter human subjects for the requested cohort ('HZNU' or 'HSPH')."""
    cohort = target_cohort.strip().upper()
    if cohort not in {"HZNU", "HSPH"}:
        raise ValueError(f"Unsupported HUMAN_COHORT: {target_cohort!r}. Use 'HZNU' or 'HSPH'.")

    subs = set(df["Subject"].unique())
    is_combined = len(subs) > 18 and HSPH_SUBJECT_IDS.issubset(subs)

    if is_combined:
        mask = df["Subject"].isin(HSPH_SUBJECT_IDS)
        selected = df.loc[mask if cohort == "HSPH" else ~mask].copy()
    else:
        selected = df.copy()

    print(f"[Human cohort = {cohort}] Keeping {selected['Subject'].nunique()} subjects.")
    return selected


def compute_species_tract_auc(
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
        "Tract": df[tract_col].map(normalize_tract_name),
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
        auc_val = float(np.sum(np.diff(x[ok]) * (y[ok][:-1] + y[ok][1:]) * 0.5)) if ok.sum() >= 2 else np.nan
        records.setdefault(sub, {})[tract] = auc_val

    return pd.DataFrame.from_dict(records, orient="index").reindex(columns=TRACTS_18).sort_index()


def compute_tract_sfc_difference(
    human_csv: Path, macaque_csv: Path, human_cohort: str = HUMAN_COHORT
) -> pd.DataFrame:
    """Compute signed cross-species WM-SFC AUC difference (Human - Macaque)."""
    human_auc = compute_species_tract_auc(human_csv, "Human", human_cohort)
    macaque_auc = compute_species_tract_auc(macaque_csv, "Macaque")

    rows = []
    for tract in TRACTS_18:
        hv = human_auc[tract].dropna().to_numpy(dtype=float)
        mv = macaque_auc[tract].dropna().to_numpy(dtype=float)
        h_mean = float(hv.mean()) if hv.size else np.nan
        m_mean = float(mv.mean()) if mv.size else np.nan
        diff = h_mean - m_mean

        # Pooled Cohen's d
        if hv.size >= 2 and mv.size >= 2:
            pooled = np.sqrt(((hv.size - 1) * hv.var(ddof=1) + (mv.size - 1) * mv.var(ddof=1)) / (hv.size + mv.size - 2))
            cohen_d = diff / pooled if pooled > 0 else np.nan
        else:
            cohen_d = np.nan

        rows.append({
            "tract": tract,
            "score": diff,
            "abs_score": abs(diff),
            "human_sfc_auc": h_mean,
            "macaque_sfc_auc": m_mean,
            "cohen_d": cohen_d,
            "n_human": int(hv.size),
            "n_macaque": int(mv.size),
        })

    return pd.DataFrame(rows)


# =============================================================================
# 2. AHBA Tract-by-Gene Expression Loading / Extraction
# =============================================================================
def _patch_abagen_pandas_compat(abagen_module: Any) -> None:
    """Patch legacy pandas calls inside abagen when running on pandas>=3."""
    if "inplace" not in inspect.signature(pd.DataFrame.set_axis).parameters:
        orig_set_axis = pd.DataFrame.set_axis

        def _set_axis_compat(self, labels, axis=0, copy=None, inplace=None):
            res = orig_set_axis(self, labels, axis=axis, copy=copy)
            if inplace:
                self.__dict__.update(res.__dict__)
                return None
            return res

        pd.DataFrame.set_axis = _set_axis_compat  # type: ignore[assignment]

    if not hasattr(pd.DataFrame, "append"):
        pd.DataFrame.append = lambda self, other, ignore_index=False, verify_integrity=False, sort=False: pd.concat(
            [self, *(other if isinstance(other, (list, tuple)) else [other])],
            ignore_index=ignore_index, verify_integrity=verify_integrity, sort=sort,
        )

    if hasattr(abagen_module, "probes_") and hasattr(abagen_module, "io"):
        io_mod = abagen_module.io
        abagen_module.probes_._groupby_structure_id = (
            lambda microarray, annotation: io_mod.read_microarray(microarray).T.groupby(
                io_mod.read_annotation(annotation)["structure_id"]
            ).mean().T
        )


def load_or_extract_expression(
    expr_csv: Path,
    atlas_nii: Path | None,
    labels_csv: Path | None,
    tables_dir: Path,
) -> pd.DataFrame:
    """Load precomputed tract x gene expression CSV or extract via abagen."""
    if expr_csv.exists():
        expr_df = read_csv_robust(expr_csv)
        tract_col = expr_df.columns[0]
        expr_df[tract_col] = expr_df[tract_col].map(normalize_tract_name)
        expr_df = expr_df.dropna(subset=[tract_col]).set_index(tract_col)
        expr_df.index.name = "tract"
        expr_df = expr_df.apply(pd.to_numeric, errors="coerce")
        print(f"[AHBA] Loaded expression matrix: {expr_df.shape[0]} tracts x {expr_df.shape[1]} genes.")
        return expr_df

    if atlas_nii is None or labels_csv is None:
        raise FileNotFoundError(
            f"Expression CSV not found ({expr_csv}) and --atlas-nii/--labels-csv not provided."
        )

    try:
        import abagen  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Install `abagen` to extract expression from an atlas NIfTI.") from exc

    _patch_abagen_pandas_compat(abagen)
    labels_df = read_csv_robust(labels_csv)
    id_col = detect_column(labels_df, ["id", "label", "index"], "Atlas labels")
    tract_col = detect_column(labels_df, ["tract", "name", "tractID"], "Atlas labels")
    id_to_tract = {
        int(row[id_col]): normalize_tract_name(row[tract_col])
        for _, row in labels_df.iterrows()
    }

    print("[AHBA] Extracting tract-level expression via abagen...")
    expression, counts, report = abagen.get_expression_data(
        str(atlas_nii), return_counts=True, return_report=True
    )
    expression.index = expression.index.astype(int).map(id_to_tract)
    counts.index = counts.index.astype(int).map(id_to_tract)
    expression = expression.loc[expression.index.notna()].dropna(axis=1, how="all")
    expression.index.name = "tract"

    expression.to_csv(tables_dir / "expression_matrix.csv", encoding="utf-8-sig")
    counts.to_csv(tables_dir / "ahba_sample_counts.csv", encoding="utf-8-sig")
    (tables_dir / "abagen_report.txt").write_text(report, encoding="utf-8")
    return expression


# =============================================================================
# 3. PLS1 Modeling, Permutation Testing, and Bootstrap Gene Stability
# =============================================================================
def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    """Apply Benjamini-Hochberg FDR correction."""
    p = p_values.astype(float)
    valid = p.notna()
    out = pd.Series(np.nan, index=p.index, dtype=float)
    if not valid.any():
        return out
    ranked = p.loc[valid].sort_values()
    n = len(ranked)
    adj = (ranked * n / np.arange(1, n + 1, dtype=float))[::-1].cummin()[::-1].clip(upper=1.0)
    out.loc[adj.index] = adj
    return out


def standardize_matrix(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise z-score standardization with zero-variance guard."""
    mu = x.mean(axis=0)
    sd = x.std(axis=0, ddof=0)
    safe_sd = np.where(sd == 0.0, 1.0, sd)
    return (x - mu) / safe_sd, mu, safe_sd


def standardize_vector(y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """1D z-score standardization with zero-variance guard."""
    mu = float(y.mean())
    sd = float(y.std(ddof=0))
    safe_sd = 1.0 if sd == 0.0 else sd
    return (y - mu) / safe_sd, mu, safe_sd


def zscore_1d(v: np.ndarray) -> np.ndarray:
    """Z-score a 1D array across entries."""
    arr = np.asarray(v, dtype=float)
    sd = float(arr.std(ddof=0))
    return np.zeros_like(arr) if sd == 0.0 else (arr - float(arr.mean())) / sd


def fit_pls1(expression_df: pd.DataFrame, y_series: pd.Series) -> dict[str, Any]:
    """Fit sign-aligned PLS1 model on standardized X and Y."""
    var_mask = expression_df.std(axis=0, ddof=0) > 0
    expr_used = expression_df.loc[:, var_mask].copy()

    X = expr_used.to_numpy(dtype=float)
    y = y_series.to_numpy(dtype=float)
    Xz, _, x_std = standardize_matrix(X)
    yz, _, _ = standardize_vector(y)

    pls = PLSRegression(n_components=1, scale=False)
    pls.fit(Xz, yz.reshape(-1, 1))

    x_scores = pls.x_scores_.ravel().copy()
    weights = pls.x_weights_.ravel().copy()
    loadings = pls.x_loadings_.ravel().copy()
    coefs = np.asarray(pls.coef_).reshape(-1).copy()

    r_val, p_val = pearsonr(x_scores, yz)
    sign = 1.0 if r_val >= 0 else -1.0
    x_scores *= sign
    weights *= sign
    loadings *= sign
    coefs *= sign
    r_val, p_val = pearsonr(x_scores, yz)

    unstd_weights = weights / x_std
    weight_z = zscore_1d(unstd_weights)
    loading_z = zscore_1d(loadings)

    n = yz.size
    x_var_pct = float(np.sum(np.outer(x_scores, loadings) ** 2) / np.sum(Xz ** 2) * 100.0)
    y_var_pct = float((r_val ** 2) * 100.0)
    cov_obs = float(np.abs(np.dot(x_scores - x_scores.mean(), yz - yz.mean()) / max(n - 1, 1)))

    tract_scores = pd.DataFrame({
        "tract": expr_used.index,
        "y": y,
        "y_z": yz,
        "pls1_score": x_scores,
        "pls1_score_z": zscore_1d(x_scores),
    })

    gene_weights = pd.DataFrame({
        "gene": expr_used.columns,
        "original_weight": weights,
        "unstandardized_weight": unstd_weights,
        "weight_zscore": weight_z,
        "loading": loadings,
        "loading_zscore": loading_z,
        "coefficient": coefs,
        "abs_weight": np.abs(weights),
        "abs_unstandardized_weight": np.abs(unstd_weights),
    })

    return {
        "expr_used": expr_used,
        "Xz": Xz,
        "yz": yz,
        "tract_scores": tract_scores,
        "gene_weights": gene_weights,
        "r_obs": float(r_val),
        "p_param": float(p_val),
        "y_r2": float(r2_score(yz, pls.predict(Xz).ravel())),
        "x_var_pct": x_var_pct,
        "y_var_pct": y_var_pct,
        "cov_obs": cov_obs,
    }


def run_pls1_gram_permutation(
    Xz: np.ndarray, yz: np.ndarray, n_perms: int = N_PERMUTATIONS, seed: int = PERM_SEED
) -> tuple[float, np.ndarray, float]:
    """Run exact full-refit PLS1 shared-covariance permutations via Gram matrix."""
    n = yz.size
    G = Xz @ Xz.T
    cov_obs = float(np.sqrt(max(float(yz @ G @ yz), 0.0)) / max(n - 1, 1))

    rng = np.random.default_rng(seed)
    Y_perm = np.array([rng.permutation(yz) for _ in range(n_perms)], dtype=float)
    cov_perm = np.sqrt(np.maximum(np.einsum("bi,ij,bj->b", Y_perm, G, Y_perm), 0.0)) / max(n - 1, 1)
    p_perm = float((np.sum(cov_perm >= cov_obs - 1e-12) + 1.0) / (n_perms + 1.0))
    return cov_obs, cov_perm, p_perm


def run_multicomponent_summary(
    Xz: np.ndarray, yz: np.ndarray, n_components: int = N_COMPONENTS
) -> pd.DataFrame:
    """Summarize variance and shared covariance explained by PLS1..PLSk."""
    k = min(max(int(n_components), 1), Xz.shape[0], Xz.shape[1])
    model = PLSRegression(n_components=k, scale=False)
    model.fit(Xz, yz.reshape(-1, 1))

    x_ss = float(np.sum(Xz ** 2))
    y_ss = float(np.sum(yz ** 2))
    n = Xz.shape[0]
    rows = []
    for c in range(k):
        sc = model.x_scores_[:, c]
        xl = model.x_loadings_[:, c]
        yl = model.y_loadings_[:, c]
        cov = float(abs(np.dot(sc - sc.mean(), yz - yz.mean()) / max(n - 1, 1)))
        r_c, p_c = pearsonr(sc, yz)
        rows.append({
            "component": f"PLS{c + 1}",
            "shared_covariance": cov,
            "x_var_explained_pct": float(np.sum(np.outer(sc, xl) ** 2) / x_ss * 100.0),
            "y_var_explained_pct": float(np.sum(np.outer(sc, yl) ** 2) / y_ss * 100.0),
            "pearson_r": float(abs(r_c)),
            "parametric_p": float(p_c),
        })
    return pd.DataFrame(rows)


def bootstrap_pls1_genes(
    pls_out: dict[str, Any],
    y_series: pd.Series,
    n_bootstraps: int = N_BOOTSTRAPS,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Estimate gene weight stability via tract-level bootstrap resampling."""
    expr_used = pls_out["expr_used"]
    X = expr_used.to_numpy(dtype=float)
    y = y_series.loc[expr_used.index].to_numpy(dtype=float)
    ref_w = pls_out["gene_weights"]["original_weight"].to_numpy(dtype=float)

    rng = np.random.default_rng(seed)
    collected = np.full((n_bootstraps, X.shape[1]), np.nan, dtype=float)
    valid_count = 0

    for b in range(n_bootstraps):
        idx = rng.integers(0, X.shape[0], size=X.shape[0])
        Xb, _, _ = standardize_matrix(X[idx])
        yb, _, _ = standardize_vector(y[idx])
        if np.allclose(yb, 0.0):
            continue
        # PLS1 x_weights equals normalized Xb.T @ yb (exact, orders of magnitude faster)
        w = Xb.T @ yb
        norm_w = float(np.linalg.norm(w))
        if norm_w <= 0.0:
            continue
        w = w / norm_w
        if np.dot(w, ref_w) < 0:
            w = -w
        collected[b] = w
        valid_count += 1

    w_mean = np.nanmean(collected, axis=0)
    w_std = np.nanstd(collected, axis=0, ddof=1)
    w_std = np.where(w_std == 0.0, np.nan, w_std)
    z_score = w_mean / w_std
    p_val = pd.Series(2.0 * norm.sf(np.abs(z_score)))
    q_val = benjamini_hochberg(p_val)

    res = pls_out["gene_weights"].copy()
    res["weight_mean"] = w_mean
    res["weight_std"] = w_std
    res["z_score"] = z_score
    res["abs_z_score"] = np.abs(z_score)
    res["p_value"] = p_val.to_numpy(dtype=float)
    res["q_value"] = q_val.to_numpy(dtype=float)
    res["n_bootstraps_used"] = valid_count
    res["sign"] = np.where(res[SELECTION_WEIGHT_COL] >= 0, "positive", "negative")
    return res.sort_values(["abs_z_score", "q_value"], ascending=[False, True]).reset_index(drop=True)


def select_top_genes(
    bootstrap_df: pd.DataFrame,
    q_threshold: float | None = GENE_Q_THRESHOLD,
    top_n: int | None = TOP_GENE_COUNT,
    weight_col: str = SELECTION_WEIGHT_COL,
) -> pd.DataFrame:
    """Filter significant genes by BH-FDR q-value and rank by |weight|."""
    df = bootstrap_df.copy()
    if q_threshold is not None:
        df = df.loc[df["q_value"] < q_threshold].copy()
    if df.empty:
        return df
    df["_abs_rank"] = df[weight_col].abs()
    df = df.sort_values(["_abs_rank", "q_value", "p_value"], ascending=[False, True, True]).drop(columns="_abs_rank")
    if top_n is not None:
        df = df.head(int(top_n))
    return df.reset_index(drop=True)


# =============================================================================
# 4. Cell-Type Hypergeometric Enrichment
# =============================================================================
def run_celltype_enrichment(
    selected_genes: list[str],
    background_genes: list[str],
    celltype_csv: Path,
    direction: str,
) -> pd.DataFrame:
    """Run hypergeometric enrichment over cell-type marker sets with BH-FDR."""
    ct_df = read_csv_robust(celltype_csv)
    if not {"gene", "class"}.issubset(ct_df.columns):
        raise ValueError("Cell-type CSV must contain 'gene' and 'class' columns.")

    bg = {str(g).strip().upper() for g in background_genes if str(g).strip()}
    sel = {str(g).strip().upper() for g in selected_genes if str(g).strip()} & bg
    if not sel:
        return pd.DataFrame(columns=[
            "class", "background_size", "selected_size", "gene_set_size",
            "overlap_size", "enrichment_ratio", "p_value", "q_value", "direction", "overlap_genes",
        ])

    ct_df = ct_df.copy()
    ct_df["gene"] = ct_df["gene"].astype(str).str.upper().str.strip()
    ct_df["class"] = ct_df["class"].astype(str).str.strip()

    total_bg, n_sel = len(bg), len(sel)
    records = []
    for cls_name, grp in ct_df.groupby("class", sort=True):
        gset = set(grp["gene"]) & bg
        if not gset:
            continue
        overlap = sorted(sel & gset)
        p_val = float(hypergeom.sf(len(overlap) - 1, total_bg, len(gset), n_sel))
        er = (len(overlap) / n_sel) / (len(gset) / total_bg)
        records.append({
            "class": cls_name,
            "background_size": total_bg,
            "selected_size": n_sel,
            "gene_set_size": len(gset),
            "overlap_size": len(overlap),
            "enrichment_ratio": float(er),
            "p_value": p_val,
            "overlap_genes": ";".join(overlap),
        })

    out = pd.DataFrame(records).sort_values("p_value", ascending=True).reset_index(drop=True)
    if out.empty:
        return out
    out["q_value"] = benjamini_hochberg(out["p_value"])
    out["direction"] = direction
    return out.sort_values(["q_value", "p_value"], ascending=[True, True]).reset_index(drop=True)


# =============================================================================
# CLI Entry Point
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Figure 6 Step 1: SFC difference, PLS1, and cell-type enrichment.")
    parser.add_argument("--human-csv", type=Path, default=HUMAN_DATA_PATH, help="Path to human AFQ CSV.")
    parser.add_argument("--macaque-csv", type=Path, default=MACAQUE_DATA_PATH, help="Path to macaque AFQ CSV.")
    parser.add_argument("--expr-csv", type=Path, default=EXPRESSION_MATRIX_PATH, help="Path to AHBA expression CSV.")
    parser.add_argument("--celltype-csv", type=Path, default=CELLTYPE_CSV_PATH, help="Path to cell-type marker CSV.")
    parser.add_argument("--atlas-nii", type=Path, default=TRACT_ATLAS_NII, help="Optional tract atlas NIfTI for abagen.")
    parser.add_argument("--labels-csv", type=Path, default=TRACT_LABELS_CSV, help="Optional tract labels CSV for abagen.")
    parser.add_argument("--cohort", choices=["HZNU", "HSPH"], default=HUMAN_COHORT, help="Human cohort.")
    parser.add_argument("--n-perms", type=int, default=N_PERMUTATIONS, help="PLS1 permutation count.")
    parser.add_argument("--n-bootstraps", type=int, default=N_BOOTSTRAPS, help="PLS1 bootstrap count.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory.")
    args = parser.parse_args()

    cohort = args.cohort.upper()
    out_dir = args.output_dir.resolve()
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compute tract-wise cross-species WM-SFC AUC differences
    diff_df = compute_tract_sfc_difference(args.human_csv, args.macaque_csv, human_cohort=cohort)
    diff_df.to_csv(tables_dir / "tract_difference.csv", index=False, encoding="utf-8-sig")

    # 2. Load or extract AHBA expression and align tracts
    expr_df = load_or_extract_expression(args.expr_csv, args.atlas_nii, args.labels_csv, tables_dir)
    shared_tracts = [t for t in TRACTS_18 if t in expr_df.index and t in set(diff_df["tract"])]
    if len(shared_tracts) < 3:
        raise ValueError(f"Insufficient overlapping tracts between SFC difference and expression ({len(shared_tracts)}).")

    aligned_diff = diff_df.set_index("tract").loc[shared_tracts].reset_index()
    aligned_expr = expr_df.loc[shared_tracts].copy()
    aligned_diff[["tract", "score"]].to_csv(tables_dir / "tract_difference_aligned.csv", index=False, encoding="utf-8-sig")
    aligned_expr.to_csv(tables_dir / "expression_matrix_aligned.csv", encoding="utf-8-sig")

    # 3. Fit PLS1, permutation test, and bootstrap stability
    y_series = aligned_diff.set_index("tract")["score"]
    pls_out = fit_pls1(aligned_expr, y_series)
    cov_obs, cov_perm, p_perm_cov = run_pls1_gram_permutation(pls_out["Xz"], pls_out["yz"], args.n_perms, PERM_SEED)
    comp_df = run_multicomponent_summary(pls_out["Xz"], pls_out["yz"], N_COMPONENTS)
    bootstrap_df = bootstrap_pls1_genes(pls_out, y_series, args.n_bootstraps, BOOTSTRAP_SEED)
    top_genes_df = select_top_genes(bootstrap_df, GENE_Q_THRESHOLD, TOP_GENE_COUNT, SELECTION_WEIGHT_COL)

    # Save PLS tables and gene lists (ready for Metascape GO/KEGG upload)
    pls_out["tract_scores"].to_csv(tables_dir / "tract_pls1_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"perm_shared_cov": cov_perm}).to_csv(tables_dir / "pls1_perm_null_cov.csv", index=False, encoding="utf-8-sig")
    comp_df.to_csv(tables_dir / "pls_component_summary.csv", index=False, encoding="utf-8-sig")
    bootstrap_df.to_csv(tables_dir / "gene_pls1_bootstrap_results.csv", index=False, encoding="utf-8-sig")
    top_genes_df.to_csv(tables_dir / "top_significant_genes.csv", index=False, encoding="utf-8-sig")

    pos_genes = top_genes_df.loc[top_genes_df[SELECTION_WEIGHT_COL] > 0].sort_values(SELECTION_WEIGHT_COL, ascending=False)["gene"].tolist()
    neg_genes = top_genes_df.loc[top_genes_df[SELECTION_WEIGHT_COL] < 0].sort_values(SELECTION_WEIGHT_COL, ascending=True)["gene"].tolist()
    (tables_dir / "top_genes_pos.txt").write_text("\n".join(pos_genes), encoding="utf-8")
    (tables_dir / "top_genes_neg.txt").write_text("\n".join(neg_genes), encoding="utf-8")

    # 4. Run cell-type enrichment when marker CSV is available
    if args.celltype_csv.exists():
        bg_genes = pls_out["expr_used"].columns.tolist()
        ct_pos = run_celltype_enrichment(pos_genes, bg_genes, args.celltype_csv, direction="positive")
        ct_neg = run_celltype_enrichment(neg_genes, bg_genes, args.celltype_csv, direction="negative")
        ct_pos.to_csv(tables_dir / "celltype_enrichment_positive.csv", index=False, encoding="utf-8-sig")
        ct_neg.to_csv(tables_dir / "celltype_enrichment_negative.csv", index=False, encoding="utf-8-sig")
        pd.concat([ct_pos, ct_neg], ignore_index=True).to_csv(
            tables_dir / "celltype_enrichment_results.csv", index=False, encoding="utf-8-sig"
        )
    else:
        print(f"[Skip] Cell-type CSV not found: {args.celltype_csv}")

    summary = {
        "cohort": cohort,
        "n_tracts": len(shared_tracts),
        "n_genes": int(pls_out["expr_used"].shape[1]),
        "pls1_r": pls_out["r_obs"],
        "pls1_p_param": pls_out["p_param"],
        "pls1_x_var_pct": pls_out["x_var_pct"],
        "pls1_y_var_pct": pls_out["y_var_pct"],
        "pls1_shared_cov": cov_obs,
        "pls1_p_perm_cov": p_perm_cov,
        "n_permutations": int(args.n_perms),
        "n_bootstraps": int(args.n_bootstraps),
        "n_top_genes_pos": len(pos_genes),
        "n_top_genes_neg": len(neg_genes),
    }
    (tables_dir / "pls1_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"[Done] Cohort={cohort} | n_tracts={len(shared_tracts)}, n_genes={summary['n_genes']} | "
        f"r={pls_out['r_obs']:.4f}, cov={cov_obs:.2f}, p_perm,cov={p_perm_cov:.4f} | "
        f"top genes: +{len(pos_genes)} / -{len(neg_genes)}\n"
        f"[Saved] All tables exported to {tables_dir}"
    )


if __name__ == "__main__":
    main()
