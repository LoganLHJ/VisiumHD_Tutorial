"""Run the HD-02 domain pipeline on another Visium HD section, unchanged.

Used by Step 09 (replication). Every step calls the same functions as Steps 02-04,
with the parameters HD-02 used, so a difference between sections cannot come from
a difference in code.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from PIL import Image
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from visium_methods import (bin_area_fraction, compartment_domains, domain_jaccard, embed_split,
                            failed_capture_blocks, fit_grid_basis, grid_adjacency, label_compartments, segment_bone_matrix,
                            smooth_embedding, split_counts, stability_class)

SUFFIXES = {
    "h5": "_filtered_feature_bc_matrix.h5",
    "positions": "_tissue_positions.parquet",
    "image": "_tissue_hires_image.png",
}


def section_files(data_dir: Path, prefix: str) -> dict:
    return {k: Path(data_dir) / f"{prefix}{s}" for k, s in SUFFIXES.items()}


def load_section(files: dict):
    adata = sc.read_10x_h5(files["h5"], gex_only=True)
    adata.var_names_make_unique()
    pos = pd.read_parquet(files["positions"]).set_index("barcode")
    missing = adata.obs_names.difference(pos.index)
    if len(missing):
        raise ValueError(f"{len(missing)} matrix barcodes have no coordinates")
    pos = pos.loc[adata.obs_names]
    for col in ("array_row", "array_col"):
        adata.obs[col] = pos[col].to_numpy()
    adata.obsm["spatial"] = pos[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
    adata.obs["total_counts"] = np.asarray(adata.X.sum(axis=1)).ravel()
    return adata


def bin_size_um(adata) -> int | None:
    """Bin size from Space Ranger barcodes such as s_056um_00010_00020-1."""
    first = str(adata.obs_names[0])
    if first.startswith("s_") and "um_" in first:
        return int(first[2:first.index("um_")])
    return None


def histology_compartments(adata, image_path, threshold: float = 0.5, max_failed_fraction: float = 0.5):
    """Step 02 logic: H&E segmentation, per-bin bone fraction, capture-failure blocks, cross-check with depth.

    Returns (bone, keep, checks). `keep` is False for bins in failed-capture blocks;
    the depth cross-check is computed on kept bins only. `bone` is None when the
    section cannot be used (grid/image mismatch or too much failed capture).
    """
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    rows, cols, xy = adata.obs["array_row"].to_numpy(), adata.obs["array_col"].to_numpy(), adata.obsm["spatial"]
    origin, a, b, rms = fit_grid_basis(rows, cols, xy)
    step = float((np.linalg.norm(a) + np.linalg.norm(b)) / 2)
    inside = (xy.min() > step / 2 and xy[:, 0].max() + step / 2 < rgb.shape[1]
              and xy[:, 1].max() + step / 2 < rgb.shape[0])
    checks = {"grid_fit_rms_px": rms, "footprints_inside_image": bool(inside)}
    if rms >= 1.0 or not inside:
        return None, None, checks
    mask, _, _ = segment_bone_matrix(rgb)
    fraction = bin_area_fraction(mask, rows, cols, xy)
    bone = fraction >= threshold
    total = adata.obs["total_counts"].to_numpy()
    failed = failed_capture_blocks(total, bone, rows, cols)
    keep = ~failed
    checks["failed_capture_bins"] = int(failed.sum())
    if failed.mean() > max_failed_fraction:
        return None, None, checks
    checks.update(spearman_bone_fraction_vs_log_depth=float(spearmanr(fraction[keep], np.log10(total[keep] + 1))[0]),
                  cohen_kappa_vs_depth=float(cohen_kappa_score(bone[keep], label_compartments(total[keep]))),
                  n_bone=int(bone[keep].sum()), n_marrow=int((~bone[keep]).sum()))
    checks["passed"] = checks["spearman_bone_fraction_vs_log_depth"] < -0.3 and checks["cohen_kappa_vs_depth"] > 0.4
    adata.obs["bone_fraction"] = fraction
    return bone, keep, checks


def section_domains(adata, bone, resolution: float, n_pcs: int, split_seeds, rings: int = 2,
                    n_neighbors: int = 15, min_jaccard: float = 0.5, seed: int = 42):
    """Step 03-04 logic: split counts, Pearson PCA, compartment-aware smoothing, Leiden, per-domain stability.

    Returns (labels with unstable domains merged, stability table, test counts).
    """
    counts = sparse.csr_matrix(adata.X)
    rows, cols = adata.obs["array_row"].to_numpy(), adata.obs["array_col"].to_numpy()
    A = grid_adjacency(rows, cols, groups=bone)
    labs = {}
    for s in split_seeds:
        pcs, _ = embed_split(counts, s)
        labs[s] = np.asarray(compartment_domains(smooth_embedding(pcs, A, rings), bone, n_pcs=n_pcs,
                                                 resolution=resolution, n_neighbors=n_neighbors, seed=seed))
    marrow = ~bone
    ref = split_seeds[0]
    J = pd.concat([domain_jaccard(labs[ref][marrow], labs[s][marrow]) for s in split_seeds[1:]], axis=1)
    med = J.median(axis=1)
    sizes = pd.Series(labs[ref][marrow]).value_counts()
    stab = pd.DataFrame({"n_bins": sizes, "median_jaccard": med})
    stab["stability"] = [stability_class(v) for v in stab["median_jaccard"]]
    stab.loc["bone"] = [int(bone.sum()), 1.0, "fixed by histology"]
    unstable = stab.index[stab["stability"] == "unstable"]
    labels = np.where(np.isin(labs[ref], unstable), "marrow_unstable", labs[ref])
    _, test = split_counts(counts, seed=ref)
    return labels, stab, test


def pooled_log_cpm(counts, labels, var_names, genes, domains) -> pd.DataFrame:
    """Pooled log2 CPM per domain for the given genes (domains x genes)."""
    counts = sparse.csr_matrix(counts)
    idx = pd.Index(var_names).get_indexer(genes)
    out = {}
    for d in domains:
        m = np.asarray(labels) == d
        lib = counts[m].sum()
        out[d] = np.log2((np.asarray(counts[m][:, idx].sum(axis=0)).ravel() + 0.5) / lib * 1e6)
    return pd.DataFrame(out, index=list(genes)).T


def _centred_corr(ref_profile, query_profile):
    r_c = ref_profile.sub(ref_profile.mean(axis=0), axis=1)
    q_c = query_profile.sub(query_profile.mean(axis=0), axis=1)
    return pd.DataFrame({q: [np.corrcoef(r_c.loc[d], q_c.loc[q])[0, 1] for d in r_c.index] for q in q_c.index},
                        index=r_c.index)


def match_domains(ref_profile: pd.DataFrame, query_profile: pd.DataFrame, min_r: float = 0.5,
                  bone: str = "bone") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match reference domains to query domains.

    Bone is defined by histology in both sections, so bone is paired with bone; its
    correlation (profiles centred across all domains) is reported as a check.

    Marrow domains are matched by reciprocal best Pearson correlation of profiles
    centred across the *marrow* domains of each section. Centring within marrow
    matters: with bone included, a section with a single marrow domain has a
    profile that is just "not bone", and any marrow domain would correlate with it.
    Centring also removes depth and probe-efficiency differences between sections.
    If either section has fewer than two marrow domains, marrow matching is not
    assessable and is reported as such.
    """
    rows = []
    corr_all = _centred_corr(ref_profile, query_profile)
    if bone in ref_profile.index and bone in query_profile.index:
        r = float(corr_all.loc[bone, bone])
        rows.append({"reference_domain": bone, "best_query_domain": bone, "r": r, "reciprocal": True,
                     "replicated": r >= min_r, "note": "paired by histology"})
    ref_m = [d for d in ref_profile.index if d != bone]
    q_m = [d for d in query_profile.index if d != bone]
    corr = pd.DataFrame()
    if len(ref_m) >= 2 and len(q_m) >= 2:
        corr = _centred_corr(ref_profile.loc[ref_m], query_profile.loc[q_m])
        for d in corr.index:
            q = corr.loc[d].idxmax()
            reciprocal = corr[q].idxmax() == d
            rows.append({"reference_domain": d, "best_query_domain": q, "r": float(corr.loc[d, q]),
                         "reciprocal": bool(reciprocal),
                         "replicated": bool(reciprocal and corr.loc[d, q] >= min_r),
                         "note": "marrow-centred profiles"})
    else:
        for d in ref_m:
            rows.append({"reference_domain": d, "best_query_domain": None, "r": np.nan, "reciprocal": False,
                         "replicated": False,
                         "note": f"not assessable: {len(q_m)} reproducible marrow domain(s) in query, need 2"})
    return pd.DataFrame(rows), corr
