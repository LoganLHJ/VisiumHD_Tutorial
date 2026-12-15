# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 03 · Normalization and Highly Variable Genes
#
# **Goal**: Normalize gene expression data, apply log transformation, and identify highly variable genes (HVGs) for downstream analysis.
#
# **Input**: results/adata/02_qc.h5ad
#
# **Output**: results/adata/03_normalized.h5ad, normalization figures, and summary tables
#
# **Note**: Original raw counts are preserved before normalization. All genes are retained, and QC filtering was not applied in Step 2.

# %% [markdown]
# ## 1 · Imports and reproducible paths

# %%
from pathlib import Path
from importlib.metadata import version
import sys
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
import matplotlib.pyplot as plt


def setup_normalization_paths():
    cwd = Path.cwd().resolve()
    root = next((p for p in (cwd, *cwd.parents) if (p / "data").is_dir() and (p / "results").is_dir()), None)
    if root is None:
        raise FileNotFoundError("Run inside visium_hd_tutorial or its notebooks directory")
    input_path = root / "results" / "adata" / "02_qc.h5ad"
    output_path = root / "results" / "adata" / "03_normalized.h5ad"
    figures = root / "results" / "figures"
    tables = root / "results" / "tables"
    for directory in (output_path.parent, figures, tables):
        directory.mkdir(parents=True, exist_ok=True)
    assert input_path.is_file(), f"Missing input: {input_path}. Run 02_quality_control.ipynb first."
    return root, input_path, output_path, figures, tables


ROOT, INPUT, OUTPUT, FIGURES, TABLES = setup_normalization_paths()
print("Python:", sys.executable)
print("Scanpy:", version("scanpy"))
print("Project root:", ROOT)
print("Input:", INPUT.relative_to(ROOT))


# %% [markdown]
# ## 2 · Load QC AnnData and validate raw counts
#
# Load the QC-processed AnnData file from Step 2 and verify that the raw gene expression counts, spatial coordinates, and QC metrics are valid before normalization.

# %%
def load_and_validate_qc(input_path):
    adata = sc.read_h5ad(input_path)
    assert sparse.issparse(adata.X), "Expected a sparse count matrix"
    assert adata.obs_names.is_unique and adata.var_names.is_unique
    assert "spatial" in adata.obsm and adata.obsm["spatial"].shape == (adata.n_obs, 2)
    assert "total_counts" in adata.obs and "n_genes_by_counts" in adata.obs
    assert adata.n_obs > 0 and adata.n_vars > 0
    assert np.isfinite(adata.X.data).all()
    assert np.all(adata.X.data >= 0), "Counts cannot be negative"
    assert np.allclose(adata.X.data, np.rint(adata.X.data)), "Input is not integer-like raw counts"
    return adata


adata = load_and_validate_qc(INPUT)
print(adata)
print("QC filtering status:", adata.uns.get("qc_filtering", "Check Step 02 metadata"))
print("Zero-count bins:", int(np.sum(np.asarray(adata.X.sum(axis=1)).ravel() == 0)))


# %% [markdown]
# ## 3 · Preserve raw counts and calculate normalization factors
#
# Preserve the original gene expression counts and calculate total counts for each spatial bin. Set the normalization target and the number of highly variable genes (HVGs) for subsequent analysis.

# %%
def preserve_raw_counts(adata):
    # Preserve the full raw count matrix (not normalized or log-transformed).
    adata.layers["counts"] = adata.X.copy()
    raw_totals = np.asarray(adata.layers["counts"].sum(axis=1)).ravel()
    adata.obs["total_counts_before_normalization"] = raw_totals
    target_sum = 1e4
    n_top_genes = min(2000, adata.n_vars)
    return raw_totals, target_sum, n_top_genes


raw_totals, TARGET_SUM, N_TOP_GENES = preserve_raw_counts(adata)
print("Total counts before normalization (median):", float(np.median(raw_totals)))
print("Normalization target:", TARGET_SUM)
print("HVG target:", N_TOP_GENES)


# %% [markdown]
# ## 4 · Library-size normalization and log1p
#
# Normalize gene expression counts across spatial bins to a common total of 10,000, then apply log1p transformation to reduce differences in expression magnitude while preserving the original raw counts.

# %%
def normalize_and_log1p(adata, raw_totals, target_sum):
    sc.pp.normalize_total(adata, target_sum=target_sum)
    normalized_totals = np.asarray(adata.X.sum(axis=1)).ravel()
    positive = raw_totals > 0
    assert np.allclose(normalized_totals[positive], target_sum, rtol=1e-4)
    assert np.all(normalized_totals[~positive] == 0)
    sc.pp.log1p(adata)
    assert sparse.issparse(adata.X), "Expected log-normalized matrix to remain sparse"
    assert np.isfinite(adata.X.data).all()
    return normalized_totals, positive


normalized_totals, positive = normalize_and_log1p(adata, raw_totals, TARGET_SUM)
print("Normalized and log1p-transformed:", adata.shape)
print("Raw counts preserved in adata.layers['counts']:", adata.layers["counts"].shape)


# %% [markdown]
# ## 5 · Highly variable gene selection
#
# Identify highly variable genes (HVGs) using the Seurat method to select genes with high expression variability for downstream analysis. All genes are retained, and the selected HVGs are saved as a CSV file.

# %%
def select_and_save_hvgs(adata, n_top_genes, tables, root):
    sc.pp.highly_variable_genes(
        adata,
        flavor="seurat",
        n_top_genes=n_top_genes,
        subset=False,
        inplace=True,
    )
    assert "highly_variable" in adata.var
    n_hvg = int(adata.var["highly_variable"].sum())
    assert n_hvg > 0
    hvg_table = adata.var.loc[adata.var["highly_variable"], ["highly_variable", "means", "dispersions", "dispersions_norm"]].copy()
    hvg_table.index.name = "gene"
    hvg_path = tables / "03_highly_variable_genes.csv"
    hvg_table.to_csv(hvg_path)
    return n_hvg, hvg_path


n_hvg, hvg_path = select_and_save_hvgs(adata, N_TOP_GENES, TABLES, ROOT)
print("HVGs selected:", n_hvg)
print("All genes retained:", adata.n_vars)
print("Saved:", hvg_path.relative_to(ROOT))

# %% [markdown]
# ## 6 · Count splitting and Pearson-residual PCA (used for clustering)
#
# **Count splitting.** If clusters are found and then tested for markers on the same counts, the marker p-values are inflated (double dipping). Each raw count is split at random into two halves, `counts_train` and `counts_test` (binomial thinning, p = 0.5, seed 42). Everything that defines groups (Step 04) uses only `counts_train`; marker and program tests (Steps 06–07) use only `counts_test`. The bone/marrow label comes from the image (Step 02), so it uses neither half.
#
# **Pearson residuals.** `normalize_total` + `log1p` scales every bin to 10,000 counts, so low-depth bins are inflated and PC1 tracks depth. Analytic Pearson residuals model each count given the bin's depth instead. They are computed from `counts_train`; only the PCA is stored (`obsm['X_pca_pr']`). `adata.X` stays log-normalized (all counts) for display only.
#
# Bins with no training counts in the selected genes have no defined residual; they get a zero PCA row and are flagged in `obs['no_residual_pca']`.

# %%
sys.path.insert(0, str(ROOT / "src"))
from visium_methods import split_counts, pearson_pca, depth_r2

SPLIT_SEED = 42


def split_and_embed(adata, n_top_genes, n_comps=50, theta=100, seed=SPLIT_SEED):
    """Split counts and build the Pearson-residual PCA from the training half."""
    train, test = split_counts(adata.layers["counts"], seed=seed)
    adata.layers["counts_train"] = train
    adata.layers["counts_test"] = test
    pcs, usable, hvg, residual_variances, variance_ratio = pearson_pca(
        train, n_top_genes=n_top_genes, n_comps=n_comps, theta=theta, seed=42
    )
    adata.var["highly_variable_pr"] = hvg
    adata.var["residual_variances"] = residual_variances
    adata.obsm["X_pca_pr"] = pcs
    adata.obs["no_residual_pca"] = ~usable
    adata.uns["pca_pr"] = {"variance_ratio": variance_ratio, "theta": float(theta), "n_hvg": int(hvg.sum()),
                           "input_layer": "counts_train", "split_seed": int(seed)}
    log_depth = np.log1p(adata.obs["total_counts_before_normalization"].to_numpy())
    corr = [float(np.corrcoef(pcs[usable, i], log_depth[usable])[0, 1]) for i in range(5)]
    r2 = depth_r2(pcs[usable, :30], log_depth[usable])
    return int(hvg.sum()), corr, r2, int((~usable).sum())


n_hvg_pr, pc_depth_corr, depth_r2_30, n_empty_train = split_and_embed(adata, N_TOP_GENES)
print("Pearson-residual HVGs:", n_hvg_pr)
print("Corr(PC1..PC5, log depth):", np.round(pc_depth_corr, 2))
print(f"R^2 of log depth on PCs 1-30: {depth_r2_30:.2f} (all components, not only PC1)")
print("Bins without training counts in the selected genes (zero PCA row):", n_empty_train)
assert abs(pc_depth_corr[0]) < 0.5, "PC1 still dominated by depth; check the residual step"


# %% [markdown]
# ## 7 · Visualize normalization results
#
# Compare the distributions of total gene counts per spatial bin before and after normalization to verify that differences in library size have been reduced.

# %%
def plot_library_size_normalization(raw_totals, normalized_totals, positive, figures):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Before normalization
    axes[0].hist(np.log1p(raw_totals), bins=60)
    axes[0].set(
        title="Raw library sizes",
        xlabel="log1p(total UMI per bin)",
        ylabel="Number of bins",
    )

    # After normalization: avoid automatic bins for near-constant values.
    values = np.asarray(normalized_totals[positive], dtype=float).ravel()
    values = values[np.isfinite(values)]

    if values.size == 0:
        axes[1].text(
            0.5, 0.5, "No nonzero bins",
            ha="center", va="center",
            transform=axes[1].transAxes,
        )
    elif np.ptp(values) < max(1e-6, abs(np.mean(values)) * 1e-8):
        axes[1].hist(
            values,
            bins=np.linspace(np.mean(values) - 1, np.mean(values) + 1, 21),
        )
    else:
        axes[1].hist(values, bins=40)

    axes[1].set(
        title="After library-size normalization (nonzero bins)",
        xlabel="Total normalized counts",
        ylabel="Number of bins",
    )

    fig.tight_layout()
    fig.savefig(
        figures / "03_library_size_normalization.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.show()


plot_library_size_normalization(raw_totals, normalized_totals, positive, FIGURES)


# %% [markdown]
# ## 8 · Record processing metadata and save
#
# Record the normalization parameters and HVG selection results, then save the normalized gene expression data as an AnnData file for downstream analysis.

# %%
def save_normalized_data(adata, output_path, target_sum, n_top_genes, n_hvg):
    adata.uns["normalization_pipeline"] = {
        "method": "scanpy.pp.normalize_total + log1p",
        "target_sum": float(target_sum),
        "hvg_flavor": "seurat",
        "hvg_n_top_genes_requested": int(n_top_genes),
        "hvg_n_selected": int(n_hvg),
        "raw_count_layer": "counts",
        "input": "results/adata/02_qc.h5ad",
        "clustering_representation": "obsm['X_pca_pr'] (analytic Pearson residuals of counts_train, theta=100)",
        "count_split": "layers counts_train / counts_test, binomial p=0.5, seed 42",
        "compartment_for_clustering": "obs['compartment'] (H&E segmentation, Step 02)",
    }
    adata.write_h5ad(output_path)


save_normalized_data(adata, OUTPUT, TARGET_SUM, N_TOP_GENES, n_hvg)
print("Saved:", OUTPUT.relative_to(ROOT))
print("File size (MB):", round(OUTPUT.stat().st_size / (1024 ** 2), 2))


# %% [markdown]
# ## 9 · Verify the saved AnnData file
#
# Reload the saved AnnData file and verify that the normalized expression data, original raw counts, spatial coordinates, and HVG information are correctly preserved.

# %%
def verify_normalized_output(output_path, adata, n_hvg):
    check = sc.read_h5ad(output_path)
    assert check.shape == adata.shape
    assert check.obs_names.equals(adata.obs_names)
    assert check.var_names.equals(adata.var_names)
    assert np.array_equal(check.obsm["spatial"], adata.obsm["spatial"])
    assert "counts" in check.layers and sparse.issparse(check.layers["counts"])
    assert np.array_equal(check.layers["counts"].data, adata.layers["counts"].data)
    assert "highly_variable" in check.var
    assert int(check.var["highly_variable"].sum()) == n_hvg
    assert np.isfinite(check.X.data).all()
    assert "counts_train" in check.layers and "counts_test" in check.layers
    assert "compartment" in check.obs
    assert "X_pca_pr" in check.obsm and check.obsm["X_pca_pr"].shape[0] == adata.n_obs
    return check


check = verify_normalized_output(OUTPUT, adata, n_hvg)
print("PASS — 03_normalization completed")
print("AnnData:", check.shape)
print("HVGs:", n_hvg)
print("Raw count layer:", check.layers["counts"].shape)
print("Output:", OUTPUT.relative_to(ROOT))

# %% [markdown]
# ## Next: 04. Clustering
#
# In `04_clustering.ipynb`, marrow bins are clustered into spatial domains on the training half, and each domain's reproducibility is measured across ten independent count splits.
#
# **Input**: results/adata/03_normalized.h5ad
