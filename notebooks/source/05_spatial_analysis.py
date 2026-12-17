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
# # 05 · Spatial Neighborhood Analysis
#
# **Goal**: Analyze spatial relationships between neighboring bins, assess the spatial organization of Leiden clusters, and calculate Moran's I to identify spatial gene expression patterns.
#
# **Input**: results/adata/04_clustered.h5ad
#
# **Output**: results/adata/05_spatial.h5ad, spatial analysis figures, and summary tables
#
# **Note**: Spatial neighborhoods are constructed independently of gene expression similarity. QC filtering was not applied in Step 2, and tissue-image registration has not been validated.

# %% [markdown]
# ## 1 · Imports and paths

# %%
from pathlib import Path
from importlib.metadata import version
import sys
import numpy as np
import pandas as pd
import scanpy as sc
import squidpy as sq
from scipy import sparse
import matplotlib.pyplot as plt


def setup_spatial_paths():
    root = next((p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / "results/adata/04_clustered.h5ad").exists()), None)
    if root is None:
        raise FileNotFoundError("Run Step 04 first; could not locate results/adata/04_clustered.h5ad")
    input_path = root / "results/adata/04_clustered.h5ad"
    output_path = root / "results/adata/05_spatial.h5ad"
    fig_dir = root / "results/figures"
    table_dir = root / "results/tables"
    for p in (fig_dir, table_dir, output_path.parent):
        p.mkdir(parents=True, exist_ok=True)
    return root, input_path, output_path, fig_dir, table_dir


ROOT, INPUT, OUTPUT, FIG, TAB = setup_spatial_paths()
SEED = 42
print("Python:", sys.executable)
print("Scanpy:", version("scanpy"), "Squidpy:", version("squidpy"))
print("Project root:", ROOT)


# %% [markdown]
# ## 2 · Load and validate clustered data
#
# Load the clustered AnnData file from Step 4 and verify that Leiden cluster labels, spatial coordinates, neighborhood graphs, and original raw counts are correctly preserved for spatial analysis.

# %%
def load_and_validate_clustered(input_path):
    
    adata = sc.read_h5ad(input_path)
    assert "spatial" in adata.obsm and adata.obsm["spatial"].shape == (adata.n_obs, 2)
    assert np.isfinite(adata.obsm["spatial"]).all()
    assert "leiden" in adata.obs
    assert "connectivities" in adata.obsp and "distances" in adata.obsp, "Expression neighbors missing"
    assert "counts" in adata.layers and sparse.issparse(adata.layers["counts"])
    assert adata.obs_names.is_unique
    adata.obs["leiden"] = adata.obs["leiden"].astype("category")
    return adata


adata = load_and_validate_clustered(INPUT)
print("AnnData:", adata.shape)
print("Leiden clusters:", adata.obs["leiden"].nunique())
print("Spatial coordinates range:", np.min(adata.obsm["spatial"], axis=0), np.max(adata.obsm["spatial"], axis=0))


# %% [markdown]
# ## 3 · Construct a spatial neighborhood graph
#
# Visium HD bins sit on a square grid. Connect each bin to its 4 edge-sharing neighbours using the integer grid indices (`array_row`, `array_col`). A generic 6-nearest-neighbour graph is not used: on a square grid the 4 diagonal neighbours tie at the same distance, so picking 2 of them is arbitrary and makes the graph direction-biased.

# %%
def construct_spatial_neighbors(adata, n_neighbors=4):
    
    assert {"array_row", "array_col"} <= set(adata.obs.columns), "Grid indices missing (set in Step 01)"
    adata.obsm["spatial_grid"] = adata.obs[["array_col", "array_row"]].to_numpy(dtype=float)
    sq.gr.spatial_neighbors(
        adata,
        spatial_key="spatial_grid",
        coord_type="grid",
        n_neighs=n_neighbors,
        n_rings=1,
        key_added="spatial",
    )
    assert "spatial_connectivities" in adata.obsp
    assert "spatial_distances" in adata.obsp
    assert "connectivities" in adata.obsp
    W = adata.obsp["spatial_connectivities"]
    assert sparse.issparse(W) and W.shape == (adata.n_obs, adata.n_obs)
    assert W.nnz > 0
    assert (W != W.T).nnz == 0, "Spatial graph should be symmetric"
    return W


SPATIAL_N_NEIGHBORS = 4
W = construct_spatial_neighbors(adata, SPATIAL_N_NEIGHBORS)
degree = np.asarray((W > 0).sum(axis=1)).ravel()
print("Spatial graph edges (directed stored entries):", W.nnz)
print("Degree counts (edge/corner bins have fewer):", pd.Series(degree).value_counts().sort_index().to_dict())
print("Expression graph preserved:", adata.obsp["connectivities"].shape)


# %% [markdown]
# ## 4 · Visualize spatial distribution of domains
#
# Domains from Step 04 (`marrow_unstable` in grey). Coordinates only; the image overlay is in Step 02.

# %%
def plot_spatial_domains(adata, figure_dir):
    
    xy = adata.obsm["spatial"]
    categories = list(adata.obs["leiden"].cat.categories)
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(9, 8))
    for i, c in enumerate(categories):
        m = (adata.obs["leiden"] == c).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], s=4, linewidths=0, rasterized=True,
                   color="0.75" if c == "marrow_unstable" else cmap(i % 10), label=f"{c} ({m.sum():,})")
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="Image X (pixels)", ylabel="Image Y (pixels)", title=f"Domains ({len(categories)} labels)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), markerscale=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "05_spatial_domains.png", dpi=180, bbox_inches="tight")
    plt.show()


plot_spatial_domains(adata, FIG)


# %% [markdown]
# ## 5 · Spatial neighborhood enrichment
#
# Tests whether domains touch each other more or less often than expected under random relabelling.
#
# **Read with care**: domains were built from a spatially smoothed embedding, so strong self-enrichment (the diagonal) is expected by construction and is not evidence of biology. The off-diagonal pattern (which domains border which) is the descriptive part. Enrichment does not indicate cell–cell communication.

# %%
def run_neighborhood_enrichment(adata, table_dir, figure_dir, n_perms=100, seed=42):
    
    sq.gr.nhood_enrichment(
        adata,
        cluster_key="leiden",
        connectivity_key="spatial",
        n_perms=n_perms,
        seed=seed,
        n_jobs=1,
    )
    result = adata.uns["leiden_nhood_enrichment"]
    z = np.asarray(result["zscore"])
    cluster_names = adata.obs["leiden"].cat.categories.astype(str).tolist()
    assert z.shape == (len(cluster_names), len(cluster_names))
    pd.DataFrame(z, index=cluster_names, columns=cluster_names).to_csv(
        table_dir / "05_neighborhood_enrichment_zscores.csv"
    )
    ncl = len(cluster_names)
    fig, ax = plt.subplots(figsize=(max(8, ncl * 0.35), max(7, ncl * 0.32)))
    # Cap extreme z-scores only for readable visualization; full values are exported.
    heat = ax.imshow(np.clip(z, -10, 10), cmap="coolwarm", vmin=-10, vmax=10, interpolation="nearest")
    ax.set_xticks(range(ncl), cluster_names, rotation=90, fontsize=7)
    ax.set_yticks(range(ncl), cluster_names, fontsize=7)
    ax.set_xlabel("Neighbor cluster")
    ax.set_ylabel("Focal cluster")
    ax.set_title("Spatial neighborhood enrichment (z-score, display clipped ±10)")
    fig.colorbar(heat, ax=ax, shrink=0.75)
    fig.tight_layout()
    fig.savefig(figure_dir / "05_neighborhood_enrichment.png", dpi=170)
    plt.show()
    return z


N_PERMS = 100
z = run_neighborhood_enrichment(adata, TAB, FIG, n_perms=N_PERMS, seed=SEED)
print("Enrichment z-score matrix:", z.shape)

# %% [markdown]
# ## 6 · Spatial autocorrelation (Moran's I) on Pearson residuals
#
# Moran's I on log-normalized values would mostly echo the depth pattern, because depth is itself strongly spatially structured (it is the bone/marrow pattern). Moran's I is therefore computed on **analytic Pearson residuals** (all counts), which express each gene relative to what the bin's depth predicts. Moran's I of log depth is reported in the same table as a reference.
#
# **Note**: Exploratory. Spatial autocorrelation does not establish cell-type identity.

# %%
sys.path.insert(0, str(ROOT / "src"))
from visium_methods import pearson_residuals_subset


def morans_i(values, W):

    z = values - values.mean()
    return float(len(z) / W.sum() * (z @ (W @ z)) / (z @ z))


def run_candidate_gene_morans_i(adata, table_dir, figure_dir, candidate_genes, n_perms=100, seed=42):

    genes = [g for g in candidate_genes if g in adata.var_names]
    print("Genes available:", genes)
    if not genes:
        print("No candidate genes matched; Moran's I skipped (no fabricated results).")
        return None
    
    residuals = pearson_residuals_subset(adata.layers["counts"], adata.var_names.get_indexer(genes))
    tmp = sc.AnnData(residuals.astype(np.float32), obs=adata.obs[[]].copy(), var=pd.DataFrame(index=genes))
    tmp.obsp["spatial_connectivities"] = adata.obsp["spatial_connectivities"]
    moran = sq.gr.spatial_autocorr(tmp, mode="moran", genes=genes, connectivity_key="spatial_connectivities",
                                   n_perms=n_perms, seed=seed, n_jobs=1, copy=True)
    W = adata.obsp["spatial_connectivities"]
    depth_i = morans_i(np.log1p(adata.obs["total_counts"].to_numpy()), W)
    moran["input"] = "Pearson residuals (all counts)"
    moran.loc["log_depth (reference)", ["I", "input"]] = [depth_i, "log1p total counts"]
    adata.uns["moranI"] = moran.copy()
    moran.to_csv(table_dir / "05_morans_i_candidate_genes.csv")
    print(moran[["I", "pval_norm_fdr_bh"]].round(3).to_string())
    fig, ax = plt.subplots(figsize=(9, max(3, len(moran) * 0.38)))
    plot_df = moran.sort_values("I")
    colors = ["0.6" if "reference" in i else "#3b5ba5" for i in plot_df.index]
    ax.barh(plot_df.index.astype(str), plot_df["I"], color=colors)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Moran's I (Pearson residuals; grey = log depth reference)")
    ax.set_title("Spatial autocorrelation of candidate genes")
    fig.tight_layout()
    fig.savefig(figure_dir / "05_morans_i_candidate_genes.png", dpi=180)
    plt.show()
    
    return moran


CANDIDATE_GENES = ["SOST", "DMP1", "MEPE", "COL1A1", "COL1A2", "COL2A1", "ACAN", "SPP1", "BGLAP", "RUNX2",
                   "SOX9", "CTSK", "FABP4", "PLIN1", "IGKC", "DCN", "LUM", "PTPRC", "PECAM1", "VWF", "MKI67"]
moran = run_candidate_gene_morans_i(adata, TAB, FIG, CANDIDATE_GENES, n_perms=N_PERMS, seed=SEED)


# %% [markdown]
# ## 7 · Save and verify spatial analysis results
#
# Save the spatial analysis results and processing settings in an AnnData file. Reload the saved file to verify that spatial coordinates, Leiden clusters, neighbor graphs, enrichment results, and raw counts are preserved.

# %%
def save_and_verify_spatial(adata, output_path, root, spatial_n_neighbors=4,
                            n_perms=100, seed=42):
    
    adata.uns["step05_settings"] = {
        "spatial_neighbors": int(spatial_n_neighbors),
        "coord_type": "grid (array_row/array_col)",
        "nhood_permutations": int(n_perms),
        "random_seed": int(seed),
        "image_registration_verified": False,
        "qc_filters_applied": False,
    }
    adata.write_h5ad(output_path)
    check = sc.read_h5ad(output_path)
    assert check.shape == adata.shape
    assert check.obs_names.equals(adata.obs_names)
    assert check.obs["leiden"].equals(adata.obs["leiden"])
    assert np.array_equal(check.obsm["spatial"], adata.obsm["spatial"])
    assert "spatial_connectivities" in check.obsp and "spatial_distances" in check.obsp
    assert "connectivities" in check.obsp and "distances" in check.obsp
    assert "leiden_nhood_enrichment" in check.uns
    assert "counts" in check.layers and sparse.issparse(check.layers["counts"])
    return check


check = save_and_verify_spatial(adata, OUTPUT, ROOT, SPATIAL_N_NEIGHBORS, N_PERMS, SEED)
print("PASS — 05_spatial_analysis completed")
print("AnnData:", check.shape)
print("Spatial graph entries:", check.obsp["spatial_connectivities"].nnz)
print("Leiden clusters:", check.obs["leiden"].nunique())
print("Output:", OUTPUT.relative_to(ROOT))

# %% [markdown]
# ## Next: 06. Marker Analysis
#
# In `06_marker_analysis.ipynb`, domain markers are tested on the held-out counts with a spatial-block pseudobulk design.
#
# **Input**: results/adata/05_spatial.h5ad
