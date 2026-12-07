#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

NOTEBOOKS = (
    "01_data_loading.ipynb",
    "02_quality_control.ipynb",
    "03_normalization.ipynb",
    "04_clustering.ipynb",
    "05_spatial_analysis.ipynb",
    "06_marker_analysis.ipynb",
    "07_biological_annotation.ipynb",
    "08_robustness_checks.ipynb",
    "09_replication.ipynb",
)
PREFIX = "GSM9936742_HD-02"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-step", type=int, default=1, choices=range(1, 10), metavar="1-9")
    parser.add_argument("--to-step", type=int, default=9, choices=range(1, 10), metavar="1-9")
    parser.add_argument("--kernel", default=None, help="Jupyter kernel name (default: notebook metadata / Papermill default)")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print planned steps without executing")
    parser.add_argument("--project-root", type=Path, default=None, help="Project directory (default: parent of scripts/)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-diagnostics", action="store_true",
                       help="Skip the before/after method diagnostics that run after the notebooks by default")
    group.add_argument("--diagnostics-only", action="store_true",
                       help="Run only the before/after method diagnostics (no notebooks)")
    # Kept so older commands still work; diagnostics now run by default.
    parser.add_argument("--diagnostics", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def make_logger(log_dir: Path, run_id: str) -> tuple[logging.Logger, Path]:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"pipeline_{run_id}.log"
    logger = logging.getLogger("visium_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger, log_path


def run_notebooks(root: Path, selected, kernel, run_id: str, logger, log_path: Path) -> int:
    try:
        import papermill as pm
    except ImportError:
        logger.error("Papermill is not installed in this Python environment. "
                     "Install with: python -m pip install papermill ipykernel")
        return 2

    notebook_dir = root / "notebooks"
    output_dir = root / "results" / "executed_notebooks"
    output_dir.mkdir(parents=True, exist_ok=True)

    # All notebooks use Path.cwd() to discover the project root
    previous_cwd = Path.cwd()
    os.chdir(root)
    try:
        for step, name in selected:
            source = notebook_dir / name
            target = output_dir / f"{Path(name).stem}_executed_{run_id}.ipynb"
            logger.info("START %02d/09 %s", step, name)
            logger.info("Executed notebook: %s", target.relative_to(root))
            try:
                kwargs = {
                    "input_path": str(source),
                    "output_path": str(target),
                    "cwd": str(root),
                    "log_output": True,
                    "progress_bar": False,
                }
                if kernel:
                    kwargs["kernel_name"] = kernel
                pm.execute_notebook(**kwargs)
            except Exception:
                logger.error("FAILED step %02d: %s", step, name)
                logger.error("%s", traceback.format_exc())
                logger.error("Stopping pipeline; inspect %s and %s", target, log_path)
                return 1
            logger.info("PASS %02d/09 %s", step, name)
        logger.info("PIPELINE PASS — all %d selected notebooks executed", len(selected))
        return 0
    finally:
        os.chdir(previous_cwd)


# Before/after method diagnostics
def run_diagnostics(root: Path, logger, seed: int = 42, n_hvg: int = 2000, n_pcs: int = 30) -> int:
    """Compare original vs revised methods on the raw data. Returns 0 on success."""
    try:
        import numpy as np
        import pandas as pd
        import scanpy as sc
        from scipy import sparse
        from sklearn.metrics import adjusted_rand_score
        from sklearn.neighbors import NearestNeighbors
    except ImportError as exc:
        logger.error("Diagnostics need the visiumHD environment (scanpy, scikit-learn): %s", exc)
        return 2

    h5 = root / "data" / f"{PREFIX}_filtered_feature_bc_matrix.h5"
    positions = root / "data" / f"{PREFIX}_tissue_positions.parquet"
    for path in (h5, positions):
        if not path.is_file():
            logger.error("Diagnostics input missing: %s", path)
            return 2
    out_dir = root / "results" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    res: dict = {"seed": seed, "n_hvg": n_hvg, "n_pcs": n_pcs}

    logger.info("DIAGNOSTICS start: loading raw data")
    adata = sc.read_10x_h5(h5, gex_only=True)
    adata.var_names_make_unique()
    pos = pd.read_parquet(positions).set_index("barcode").loc[adata.obs_names]
    X = adata.X.tocsr().astype(np.float64)
    tot = np.asarray(X.sum(axis=1)).ravel()
    log_depth = np.log1p(tot)

    # Row-scale checklist: sparsity and row-total variability
    res["row_scale"] = {
        "shape": list(X.shape),
        "sparsity_pct": round(100 * (1 - X.nnz / (X.shape[0] * X.shape[1])), 2),
        "median_umi_per_bin": float(np.median(tot)),
        "row_total_cv": round(float(tot.std() / tot.mean()), 3),
        "bins_lt_50_umi": int((tot < 50).sum()),
    }

    # Spatial graph: square grid (4-neighbour) vs generic kNN-6 on pixel coordinates
    r = pos["array_row"].to_numpy(int)
    c = pos["array_col"].to_numpy(int)
    lookup = {(i, j): k for k, (i, j) in enumerate(zip(r, c))}
    rows, cols = [], []
    for k, (i, j) in enumerate(zip(r, c)):
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = lookup.get((i + di, j + dj))
            if n is not None:
                rows.append(k)
                cols.append(n)
    W = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(r), len(r)))
    xy = pos[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(float)
    dist, _ = NearestNeighbors(n_neighbors=7).fit(xy).kneighbors(xy)
    z = log_depth - log_depth.mean()
    res["spatial_graph"] = {
        "grid_mean_degree": round(float(W.sum(axis=1).mean()), 3),
        "knn6_median_neighbour_distances_px": np.round(np.median(dist[:, 1:], axis=0), 1).tolist(),
        "knn6_note": "neighbours 5-6 are 2 of 4 tied diagonals, chosen arbitrarily",
        "moran_I_log_depth_grid": round(float(len(z) / W.sum() * (z @ (W @ z)) / (z @ z)), 3),
    }

    # Is low depth tissue? Share of counts from marker programs in low- vs high-depth bins
    programs = {
        "bone_matrix": ["COL1A1", "COL1A2", "SPARC", "BGLAP", "IBSP", "SPP1", "COL3A1"],
        "hematopoietic": ["HBB", "HBA1", "HBA2", "PTPRC", "LYZ", "CD74", "S100A8", "S100A9"],
        "adipocyte": ["FABP4", "ADIPOQ", "PLIN1", "LPL", "CIDEC"],
    }
    low, high = tot < 50, tot >= 200
    composition = {"n_low_lt50": int(low.sum()), "n_high_ge200": int(high.sum())}
    for name, genes in programs.items():
        present = [g for g in genes if g in adata.var_names]
        s = np.asarray(X[:, adata.var_names.get_indexer(present)].sum(axis=1)).ravel()
        composition[name] = {
            "genes": present,
            "share_low_depth_pct": round(100 * s[low].sum() / tot[low].sum(), 2),
            "share_high_depth_pct": round(100 * s[high].sum() / tot[high].sum(), 2),
        }
    res["low_depth_composition"] = composition

    # Normalization: log-normalize (original) vs Pearson residuals (revised)
    def pearson_pca(counts):
        b = sc.AnnData(counts.copy())
        b.var_names = adata.var_names
        sc.experimental.pp.highly_variable_genes(b, flavor="pearson_residuals", n_top_genes=n_hvg, theta=100)
        b = b[:, b.var["highly_variable"]].copy()
        # Bins with no counts in the selected genes have undefined (0/0) residuals.
        ok = np.asarray(b.X.sum(axis=1)).ravel() > 0
        b = b[ok].copy()
        sc.experimental.pp.normalize_pearson_residuals(b, theta=100)
        sc.pp.pca(b, n_comps=50, svd_solver="arpack", random_state=seed)
        pcs = np.zeros((counts.shape[0], 50), dtype=np.float32)
        pcs[ok] = b.obsm["X_pca"]
        return pcs, np.asarray(b.uns["pca"]["variance_ratio"])

    def leiden(rep, k, resolution=0.5):
        t = sc.AnnData(np.zeros((rep.shape[0], 1), np.float32))
        t.obsm["rep"] = np.ascontiguousarray(rep[:, :k])
        sc.pp.neighbors(t, n_neighbors=15, use_rep="rep", random_state=seed, transformer="sklearn")
        sc.tl.leiden(t, resolution=resolution, flavor="igraph", directed=False, random_state=seed)
        return t.obs["leiden"].astype(str).to_numpy()

    def elbow(vr):
        x = np.arange(1, len(vr) + 1)
        v = np.array([x[-1] - 1, vr[-1] - vr[0]])
        w = np.c_[x - 1, vr - vr[0]]
        return int(x[np.argmax(np.abs(v[0] * w[:, 1] - v[1] * w[:, 0]))])

    logger.info("DIAGNOSTICS: original log-normalization PCA")
    base = sc.AnnData(adata.X.copy())
    base.var_names = adata.var_names
    sc.pp.normalize_total(base, target_sum=1e4)
    sc.pp.log1p(base)
    sc.pp.highly_variable_genes(base, flavor="seurat", n_top_genes=n_hvg)
    sc.pp.pca(base, n_comps=50, mask_var="highly_variable", svd_solver="arpack", random_state=seed)
    pcs_base, vr_base = base.obsm["X_pca"], np.asarray(base.uns["pca"]["variance_ratio"])
    del base

    logger.info("DIAGNOSTICS: Pearson-residual PCA")
    pcs_pr, vr_pr = pearson_pca(X)

    def pc_depth_corr(pcs):
        return [round(float(np.corrcoef(pcs[:, i], log_depth)[0, 1]), 2) for i in range(5)]

    logger.info("DIAGNOSTICS: clustering and stability across PC counts")
    lab_base, lab_pr = leiden(pcs_base, n_pcs), leiden(pcs_pr, n_pcs)
    ri, ci = sparse.triu(W, k=1).nonzero()
    log_depth_var = log_depth.var()
    summary = {}
    for name, pcs, vr, labels in (("original_lognorm", pcs_base, vr_base, lab_base),
                                  ("revised_pearson", pcs_pr, vr_pr, lab_pr)):
        group_mean = pd.Series(log_depth).groupby(labels).transform("mean").to_numpy()
        summary[name] = {
            "corr_PC1to5_vs_log_depth": pc_depth_corr(pcs),
            "variance_elbow_pc": elbow(vr),
            "n_clusters": int(len(set(labels))),
            "depth_variance_explained_by_clusters": round(float(group_mean.var() / log_depth_var), 3),
            "same_cluster_fraction_of_grid_edges": round(float(np.mean(labels[ri] == labels[ci])), 3),
            "ARI_vs_30pcs": {k: round(float(adjusted_rand_score(labels, leiden(pcs, k))), 3) for k in (10, 20, 40)},
        }
    res["normalization"] = summary

    # Double dipping: markers on the clustering counts vs on held-out counts (count splitting)
    logger.info("DIAGNOSTICS: count splitting")
    counts_int = X.copy()
    counts_int.data = np.rint(counts_int.data).astype(np.int64)
    train = counts_int.copy().astype(np.float64)
    train.data = rng.binomial(counts_int.data, 0.5).astype(np.float64)
    test = counts_int.astype(np.float64) - train
    train.eliminate_zeros()
    test.eliminate_zeros()
    keep = (np.asarray(train.sum(axis=1)).ravel() > 0) & (np.asarray(test.sum(axis=1)).ravel() > 0)
    train, test = train[keep], test[keep]
    pcs_train, _ = pearson_pca(train)
    lab_train = leiden(pcs_train, n_pcs)

    def marker_summary(counts, labels):
        t = sc.AnnData(counts.copy())
        t.var_names = adata.var_names
        t.obs["group"] = pd.Categorical(labels)
        sc.pp.normalize_total(t, target_sum=1e4)
        sc.pp.log1p(t)
        sc.tl.rank_genes_groups(t, "group", method="wilcoxon", tie_correct=False, pts=True)
        d = sc.get.rank_genes_groups_df(t, None)
        hit = (d["pvals_adj"] < 0.05) & (d["logfoldchanges"] >= 0.5) & (d["pct_nz_group"] >= 0.10)
        return {"n_markers": int(hit.sum()), "clusters_with_markers": int(d.loc[hit, "group"].nunique())}

    res["count_splitting"] = {
        "bins_used": int(keep.sum()),
        "n_clusters_on_train": int(len(set(lab_train))),
        "marker_rule": "padj < 0.05, log2FC >= 0.5, detected in >= 10% of cluster bins",
        "same_counts_as_clustering": marker_summary(train, lab_train),
        "held_out_counts": marker_summary(test, lab_train),
    }

    out_path = out_dir / "diagnostics.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    n = res["normalization"]
    logger.info("DIAGNOSTICS: corr(PC1, log depth) original %.2f -> revised %.2f",
                n["original_lognorm"]["corr_PC1to5_vs_log_depth"][0], n["revised_pearson"]["corr_PC1to5_vs_log_depth"][0])
    logger.info("DIAGNOSTICS: Moran's I of log depth on grid %.3f", res["spatial_graph"]["moran_I_log_depth_grid"])
    logger.info("DIAGNOSTICS PASS — %s", out_path.relative_to(root))
    return 0


def main() -> int:
    args = parse_args()
    if args.from_step > args.to_step:
        print("ERROR: --from-step must not exceed --to-step", file=sys.stderr)
        return 2

    root = (args.project_root or Path(__file__).resolve().parent.parent).expanduser().resolve()
    notebook_dir = root / "notebooks"
    log_dir = root / "results" / "logs"
    selected = [] if args.diagnostics_only else list(enumerate(NOTEBOOKS, start=1))[args.from_step - 1 : args.to_step]

    missing = [str(notebook_dir / name) for _, name in selected if not (notebook_dir / name).is_file()]
    if missing:
        print("ERROR: Missing notebook(s):\n  " + "\n  ".join(missing), file=sys.stderr)
        return 2

    print(f"Project root: {root}")
    print(f"Python: {sys.executable}")
    if selected:
        print(f"Steps: {args.from_step}–{args.to_step}")
        for step, name in selected:
            print(f"  {step:02d}: {name}")
    run_diag = args.diagnostics_only or not args.no_diagnostics
    if run_diag:
        print("Diagnostics: before/after method comparison -> results/diagnostics/diagnostics.json")
    if args.dry_run:
        print("DRY RUN — no notebooks executed or files written")
        return 0

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger, log_path = make_logger(log_dir, run_id)

    if selected:
        code = run_notebooks(root, selected, args.kernel, run_id, logger, log_path)
        if code != 0:
            return code
    if run_diag:
        try:
            code = run_diagnostics(root, logger)
        except Exception:
            logger.error("FAILED diagnostics")
            logger.error("%s", traceback.format_exc())
            return 1
        if code != 0:
            return code
    logger.info("Log: %s", log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())