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
    "10_deconvolution.ipynb",
)
PREFIX = "GSM9936742_HD-02"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-step", type=int, default=1, choices=range(1, 11), metavar="1-10")
    parser.add_argument("--to-step", type=int, default=10, choices=range(1, 11), metavar="1-10")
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
            logger.info("START %02d/%02d %s", step, len(NOTEBOOKS), name)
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
            logger.info("PASS %02d/%02d %s", step, len(NOTEBOOKS), name)
        logger.info("PIPELINE PASS — all %d selected notebooks executed", len(selected))
        return 0
    finally:
        os.chdir(previous_cwd)


# Diagnostics of the current methods' assumptions
def run_diagnostics(root: Path, logger, seed: int = 42, n_pcs: int = 30) -> int:
    """Check, on the raw HD-02 files, the assumptions the current methods rely on.

    Independent of the notebooks' outputs. Each check has a pass rule; a failed
    "required" check fails the run, an "advisory" check is reported only.
    Returns 0 when every required check passes.
    """
    try:
        import numpy as np
        import pandas as pd
        import scanpy as sc
        from PIL import Image
        from scipy.stats import spearmanr
        from sklearn.metrics import cohen_kappa_score
        sys.path.insert(0, str(root / "src"))
        import visium_methods as vm
    except ImportError as exc:
        logger.error("Diagnostics need the visiumHD environment: %s", exc)
        return 2

    files = {k: root / "data" / f"{PREFIX}{suf}" for k, suf in
             (("h5", "_filtered_feature_bc_matrix.h5"), ("pos", "_tissue_positions.parquet"),
              ("img", "_tissue_hires_image.png"))}
    for path in files.values():
        if not path.is_file():
            logger.error("Diagnostics input missing: %s", path)
            return 2
    out_dir = root / "results" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, value, passed, rule, required=True):
        checks.append({"check": name, "value": value, "rule": rule,
                       "passed": bool(passed), "required": required})

    logger.info("DIAGNOSTICS start: loading raw data")
    adata = sc.read_10x_h5(files["h5"], gex_only=True)
    adata.var_names_make_unique()
    pos = pd.read_parquet(files["pos"]).set_index("barcode").loc[adata.obs_names]
    X = adata.X.tocsr()
    tot = np.asarray(X.sum(axis=1)).ravel()
    log_depth = np.log1p(tot)
    rows, cols = pos["array_row"].to_numpy(), pos["array_col"].to_numpy()
    xy = pos[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(float)
    row_scale = {"sparsity_pct": round(100 * (1 - X.nnz / np.prod(X.shape)), 2),
                 "median_umi": float(np.median(tot)), "row_total_cv": round(float(tot.std() / tot.mean()), 3)}

    # 1. Registration: bins form a regular grid in image pixels
    _, a, b, rms = vm.fit_grid_basis(rows, cols, xy)
    check("grid_fit_rms_px", round(rms, 4), rms < 1.0, "bin centres fit a regular grid within 1 px")

    # 2. The histology label tracks depth (the segmentation found bone)
    logger.info("DIAGNOSTICS: histology label")
    rgb = np.asarray(Image.open(files["img"]).convert("RGB"))
    mask, _, _ = vm.segment_bone_matrix(rgb)
    frac = vm.bin_area_fraction(mask, rows, cols, xy)
    bone = frac >= 0.5
    rho = float(spearmanr(frac, log_depth)[0])
    kappa = float(cohen_kappa_score(bone, vm.label_compartments(tot)))
    check("spearman_bone_fraction_vs_log_depth", round(rho, 3), rho < -0.3, "< -0.3")
    check("kappa_histology_vs_depth_label", round(kappa, 3), kappa > 0.4, "> 0.4")

    # 3. Normalization removes the depth axis
    logger.info("DIAGNOSTICS: normalization")
    base = sc.AnnData(X.astype(np.float32))
    sc.pp.normalize_total(base, target_sum=1e4)
    sc.pp.log1p(base)
    sc.pp.highly_variable_genes(base, flavor="seurat", n_top_genes=2000)
    sc.pp.pca(base, n_comps=n_pcs, mask_var="highly_variable", svd_solver="arpack", random_state=seed)
    r_log = float(np.corrcoef(base.obsm["X_pca"][:, 0], log_depth)[0, 1])
    pcs, usable, *_ = vm.pearson_pca(X, n_comps=n_pcs, seed=seed)
    r_pr = float(np.corrcoef(pcs[usable, 0], log_depth[usable])[0, 1])
    r2_pr = vm.depth_r2(pcs[usable], log_depth[usable])
    check("corr_PC1_log_depth_lognorm", round(r_log, 3), True, "reference only", required=False)
    check("corr_PC1_log_depth_pearson", round(r_pr, 3), abs(r_pr) < 0.5, "|r| < 0.5")
    check("R2_log_depth_on_pearson_PCs", round(r2_pr, 3), r2_pr < 0.5, "< 0.5 (depth not dominating)", required=False)

    # 4. Count-splitting model: is the Poisson assumption reasonable?
    logger.info("DIAGNOSTICS: count-splitting model")
    size = vm.estimate_nb_size(X)
    expressed = np.asarray((X > 0).sum(axis=0)).ravel() >= 50
    med = float(np.median(size[expressed]))
    check("median_nb_size_expressed_genes", round(med, 3), med > 10,
          "> 10 for Poisson thinning to be adequate; otherwise see the NB-thinning check of Step 08", required=False)

    # 5. Calibration of the marker test under a null (random labels inside marrow)
    logger.info("DIAGNOSTICS: marker-test null calibration")
    _, test = vm.split_counts(X, seed=seed)
    rng = np.random.default_rng(seed)
    blocks = vm.spatial_blocks(rows, cols, 8)
    rates = []
    for size_fake in (1000, 3000):
        fake = np.where(bone, "bone", "other").astype(object)
        fake[rng.choice(np.flatnonzero(~bone), size_fake, replace=False)] = "fake"
        res = vm.paired_block_pseudobulk(test, fake, blocks, "fake", reference=vm.contrast_reference(fake, "fake"),
                                         gene_names=adata.var_names.to_numpy())
        rates.append(float((res["pval"] < 0.05).mean()))
        n_false = int(((res["padj"] < 0.05) & (res["log2fc_pooled"] >= 1)).sum())
        check(f"null_false_markers_{size_fake}_bins", n_false, n_false == 0, "0 markers under random labels")
    check("null_frac_p_lt_0_05", [round(r, 3) for r in rates], all(0.02 <= r <= 0.10 for r in rates), "0.02-0.10")

    required_failed = [c["check"] for c in checks if c["required"] and not c["passed"]]
    out = {"section": PREFIX, "seed": seed, "row_scale": row_scale, "checks": checks,
           "required_failed": required_failed}
    out_path = out_dir / "diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for c in checks:
        logger.info("DIAGNOSTICS %-4s %-38s %s (%s)%s",
                    "ok" if c["passed"] else ("FAIL" if c["required"] else "WARN"), c["check"], c["value"],
                    c["rule"], "" if c["required"] else " [advisory]")
    if required_failed:
        logger.error("DIAGNOSTICS FAILED — %s", ", ".join(required_failed))
        return 1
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
        print("Diagnostics: checks of the methods' assumptions -> results/diagnostics/diagnostics.json")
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