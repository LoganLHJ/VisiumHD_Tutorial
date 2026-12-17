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
# # 04 · Compartment-aware spatial domains
#
# **Goal**: Build spatial domains and keep only those that reproduce. Bone (from the H&E image) is one domain; marrow bins are clustered on a spatially smoothed Pearson-residual PCA of the training counts.
#
# **Input**: results/adata/03_normalized.h5ad
#
# **Output**: results/adata/04_clustered.h5ad, results/adata/04_split_embeddings.npz, tables `04_resolution_selection.csv`, `04_domain_stability.csv`, `04_domain_stability_all_resolutions.csv` (per-domain stability at every candidate resolution, for comparison), `04_depth_diagnostics.csv`, figures
#
# **Logic in one line**: a domain is reported only if it reappears (median Jaccard ≥ 0.5) when the whole procedure is repeated on independent count splits; the Leiden resolution is the one that puts the most marrow bins into such domains.

# %% [markdown]
# ## 1 · Imports, dependency check and project paths

# %%
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import sys
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
import matplotlib.pyplot as plt

for package in ("igraph", "leidenalg", "umap-learn"):

    try:
        print(f"{package}: {version(package)}")

    except PackageNotFoundError as exc:
        raise RuntimeError(
            f"Missing {package}. In a separate terminal run: "
            "conda install -c conda-forge python-igraph leidenalg umap-learn -y "
            "and restart the Jupyter kernel."
        ) from exc

def setup_clustering_paths():
    
    cwd = Path.cwd().resolve()
    ROOT = next((p for p in (cwd, *cwd.parents)
                 if (p / "data").is_dir() and (p / "results").is_dir()), None)
    if ROOT is None:
        raise FileNotFoundError("Run this notebook from Visium_Tutorial or its notebooks/ folder")
    INPUT = ROOT / "results/adata/03_normalized.h5ad"
    OUTPUT = ROOT / "results/adata/04_clustered.h5ad"
    FIGURES = ROOT / "results/figures"
    TABLES = ROOT / "results/tables"
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    if not INPUT.is_file():
        raise FileNotFoundError(f"Missing previous pipeline output: {INPUT}")

    return ROOT, INPUT, OUTPUT, FIGURES, TABLES


ROOT, INPUT, OUTPUT, FIGURES, TABLES = setup_clustering_paths()
print("Python:", sys.executable)
print("Scanpy:", version("scanpy"))
print("Project root:", ROOT)


# %% [markdown]
# ## 2 · Load normalized AnnData and validate inputs
#
# Load the normalized AnnData file from Step 3 and verify that the gene expression data, original raw counts, spatial coordinates, and highly variable genes (HVGs) are correctly preserved for clustering.

# %%
def load_and_validate_normalized(input_path):
    
    adata = sc.read_h5ad(input_path)
    assert adata.n_obs > 2 and adata.n_vars > 2
    assert adata.obs_names.is_unique and adata.var_names.is_unique
    assert sparse.issparse(adata.X), "Expected sparse log-normalized expression"
    assert "counts" in adata.layers and sparse.issparse(adata.layers["counts"])
    assert "highly_variable" in adata.var
    assert "compartment" in adata.obs and "X_pca_pr" in adata.obsm, "Run the updated Steps 02-03 first"
    assert "spatial" in adata.obsm and adata.obsm["spatial"].shape == (adata.n_obs, 2)
    assert np.isfinite(adata.obsm["spatial"]).all()
    assert np.isfinite(adata.X.data).all()
    assert np.isfinite(adata.layers["counts"].data).all()
    assert (adata.layers["counts"].data >= 0).all()
    n_hvg = int(adata.var["highly_variable"].sum())
    assert n_hvg >= 3, f"Insufficient HVGs: {n_hvg}"
    print(adata)
    print("HVGs:", n_hvg)
    print("Count layer:", adata.layers["counts"].shape)
    print("Spatial coordinates:", adata.obsm["spatial"].shape)

    return adata, n_hvg


adata, n_hvg = load_and_validate_normalized(INPUT)


# %% [markdown]
# ## 3 · PCA from Pearson residuals
#
# Use the Pearson-residual PCA computed in Step 03 (`obsm['X_pca_pr']`) instead of running PCA on log-normalized data, so that PC1 no longer tracks sequencing depth.

# %%
def use_pearson_pca(adata, figures, n_pcs=30):

    assert "X_pca_pr" in adata.obsm, "Run the updated 03_normalization.ipynb first"
    pcs = adata.obsm["X_pca_pr"]
    N_PCS = min(n_pcs, pcs.shape[1])
    adata.obsm["X_pca"] = pcs[:, :N_PCS].copy()
    variance_ratio = np.asarray(adata.uns["pca_pr"]["variance_ratio"])
    adata.uns["pca"] = {"variance_ratio": variance_ratio[:N_PCS], "source": "pearson_residuals"}
    assert np.isfinite(adata.obsm["X_pca"]).all()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(1, len(variance_ratio) + 1), variance_ratio, marker="o", markersize=3)
    ax.axvline(N_PCS, color="gray", linestyle="--", label=f"used: {N_PCS}")
    ax.set(xlabel="Principal component", ylabel="Explained variance ratio",
           title="PCA variance explained (Pearson residuals)")
    
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "04_pca_variance.png", dpi=180)
    plt.show()
    log_depth = np.log1p(adata.obs["total_counts"].to_numpy())
    print("PCA shape:", adata.obsm["X_pca"].shape)
    print("Corr(PC1, log depth):", round(float(np.corrcoef(adata.obsm['X_pca'][:, 0], log_depth)[0, 1]), 3))

    return N_PCS


SEED = 42
N_PCS = use_pearson_pca(adata, FIGURES, n_pcs=30)

# %% [markdown]
# ## 4 · Domains, ten count splits and per-domain stability
#
# 1. **Bone is one domain**, taken from the image (Step 02), so it is the same in every split and is not clustered.
# 2. **Compartment-aware smoothing.** Each marrow bin's PCA coordinates are averaged with its 4 grid neighbours, twice (2 rings), **using only neighbours in the same compartment**. This reduces the sampling noise of shallow bins without mixing bone signal into marrow bins at a trabecular edge.
# 3. **Ten independent count splits** (seeds below; seed 42 is the split Step 03 stored, so its labels are the pipeline's labels). For every split and resolution the whole procedure is rerun: Pearson residuals → PCA → smoothing → Leiden on an exact kNN graph. Marrow domains are named by size (`marrow_0` is the largest).
# 4. **Per-domain stability.** For each domain of a reference split, the best Jaccard overlap with any domain of each other split is taken (Hennig 2007). Its median over the other nine splits classifies the domain: < 0.5 *unstable*, 0.5–0.75 *pattern, uncertain boundary*, ≥ 0.75 *stable*.
# 5. **Resolution choice.** For each resolution, each split is used once as the reference and the share of marrow bins that fall in domains with median Jaccard ≥ 0.5 is averaged over references ("reproducible fraction"). The resolution with the highest reproducible fraction is used; ties go to the higher mean pairwise ARI. Mean ARI on marrow bins is reported alongside.
# 6. **Unstable domains are not interpreted.** In the pipeline labels (`obs['leiden']`) their bins are merged into `marrow_unstable`; the raw labels stay in `obs['domain_raw']`.

# %%
sys.path.insert(0, str(ROOT / "src"))
from visium_methods import (embed_split, grid_adjacency, smooth_embedding, compartment_domains,
                            pairwise_ari, domain_jaccard, stability_class)

SPLIT_SEEDS = (42, 7, 123, 1, 2, 3, 4, 5, 6, 8)  # 42 = the split stored by Step 03
RESOLUTIONS = (0.05, 0.1, 0.2, 0.3, 0.5)
SMOOTHING_RINGS = 2
N_NEIGHBORS = 15
MIN_JACCARD = 0.5


def embed_all_splits(adata):

    out = {42: (adata.obsm["X_pca_pr"], ~adata.obs["no_residual_pca"].to_numpy())}
    for s in SPLIT_SEEDS:
        if s != 42:
            out[s] = embed_split(adata.layers["counts"], s)
            print(f"  split {s}: embedded")

    return out


def stability_at_resolution(smoothed, bone, resolution, n_pcs, seed):

    marrow = ~bone
    labs = {s: np.asarray(compartment_domains(smoothed[s], bone, n_pcs=n_pcs, resolution=resolution,
                                              n_neighbors=N_NEIGHBORS, seed=seed)) for s in SPLIT_SEEDS}
    ari = pairwise_ari([l[marrow] for l in labs.values()])
    fractions, table42 = [], None
    for ref in SPLIT_SEEDS:

        J = pd.concat([domain_jaccard(labs[ref][marrow], labs[s][marrow]) for s in SPLIT_SEEDS if s != ref], axis=1)
        med = J.median(axis=1)
        sizes = pd.Series(labs[ref][marrow]).value_counts()
        fractions.append(float(sizes[med.index[med >= MIN_JACCARD]].sum() / marrow.sum()))
        if ref == 42:
            table42 = pd.DataFrame({"n_bins": sizes, "median_jaccard": med,
                                    "q25_jaccard": J.quantile(0.25, axis=1),
                                    "frac_splits_jaccard_ge_0_5": (J >= MIN_JACCARD).mean(axis=1)})
            
    return labs, ari, np.array(fractions), table42


def build_domains(adata, n_pcs, seed=42):

    bone = adata.obs["compartment"].to_numpy() == "bone"
    rows, cols = adata.obs["array_row"].to_numpy(), adata.obs["array_col"].to_numpy()
    embeddings = embed_all_splits(adata)
    adjacency = grid_adjacency(rows, cols, groups=bone)
    smoothed = {s: smooth_embedding(embeddings[s][0], adjacency, rings=SMOOTHING_RINGS) for s in SPLIT_SEEDS}

    selection, results, per_res = [], {}, []
    for res in RESOLUTIONS:

        labs, ari, fractions, table42 = stability_at_resolution(smoothed, bone, res, n_pcs, seed)
        results[res] = (labs, table42)
        per_res.append(table42.assign(resolution=res, stability=[stability_class(v) for v in table42["median_jaccard"]]))
        selection.append({"resolution": res,
                          "mean_n_marrow_domains": float(np.mean([len(set(l[~bone])) for l in labs.values()])),
                          "reproducible_fraction_mean": round(float(fractions.mean()), 3),
                          "reproducible_fraction_sd": round(float(fractions.std()), 3),
                          "ARI_marrow_mean": round(float(ari.mean()), 3),
                          "ARI_marrow_sd": round(float(ari.std()), 3)})
        
        print(f"  resolution {res}: reproducible fraction {fractions.mean():.3f}, marrow ARI {ari.mean():.3f}")

    selection = pd.DataFrame(selection)
    pd.concat(per_res).rename_axis("domain").to_csv(TABLES / "04_domain_stability_all_resolutions.csv")
    best = selection.sort_values(["reproducible_fraction_mean", "ARI_marrow_mean"], ascending=False).iloc[0]
    resolution = float(best["resolution"])

    labs, table42 = results[resolution]
    raw = labs[42]
    table42["stability"] = [stability_class(v) for v in table42["median_jaccard"]]
    bone_row = pd.DataFrame({"n_bins": [int(bone.sum())], "median_jaccard": [1.0], "q25_jaccard": [1.0],
                             "frac_splits_jaccard_ge_0_5": [1.0], "stability": ["fixed by histology"]}, index=["bone"])
    stability = pd.concat([bone_row, table42.sort_values("n_bins", ascending=False)])
    stability.index.name = "domain"

    unstable = set(stability.index[stability["stability"] == "unstable"])
    kept = [d for d in stability.index if d not in unstable]
    final = np.where(np.isin(raw, list(unstable)), "marrow_unstable", raw)
    categories = kept + (["marrow_unstable"] if unstable else [])
    adata.obs["domain_raw"] = pd.Categorical(raw)
    adata.obs["leiden"] = pd.Categorical(final, categories=categories)
    adata.obsm["X_pca_smoothed"] = smoothed[42][:, :n_pcs]
    adata.uns["resolution_selection"] = {k: selection[k].tolist() for k in selection.columns}
    adata.uns["domain_stability"] = {"domain": stability.index.tolist(),
                                     **{k: stability[k].tolist() for k in stability.columns}}
    np.savez_compressed(ROOT / "results/adata/04_split_embeddings.npz",
                        seeds=np.array(SPLIT_SEEDS),
                        **{f"pcs_{s}": embeddings[s][0] for s in SPLIT_SEEDS},
                        **{f"usable_{s}": embeddings[s][1] for s in SPLIT_SEEDS})
    
    return selection, stability, resolution, smoothed, bone


SEED = 42
selection_table, stability_table, LEIDEN_RESOLUTION, smoothed_by_split, bone = build_domains(adata, N_PCS, SEED)
selection_table.to_csv(TABLES / "04_resolution_selection.csv", index=False)
stability_table.to_csv(TABLES / "04_domain_stability.csv")
print()
print(selection_table.to_string(index=False))
print("\nSelected resolution:", LEIDEN_RESOLUTION)
print(stability_table.round(2).to_string())
print("\nPipeline domains:", adata.obs["leiden"].value_counts().to_dict())

# %% [markdown]
# ## 5 · Depth diagnostics
#
# PC1 alone is a weak test of depth: depth can load on several components, and smoothing averages neighbours whose depth is itself spatially structured. Three numbers are reported:
#
# - **R² of log depth on PCs 1–30**, before and after smoothing, over all bins and over marrow bins. Smoothing usually *raises* R² because it removes sampling noise from the PCs; a high R² alone does not show that domains are depth artefacts, since marrow cellularity (fatty vs haematopoietic) genuinely changes RNA content.
# - **η² of log depth by domain within marrow**: how much of the depth variation the domains capture.
# - **Depth-residualised sensitivity (the decisive check)**: the linear effect of log depth is removed from every smoothed PC within marrow, the clustering is rerun on split 42 at the same resolution, and each pipeline domain's best Jaccard with the new labels is recorded. For comparison, the same Jaccard between independent count splits (Section 4) is the noise level. A domain whose depth-residualised Jaccard is < 0.5 is flagged `depth_sensitive`: its boundary depends on the depth axis and is interpreted with that caveat.

# %%
from visium_methods import depth_r2, residualize, variance_explained_by_groups


def depth_diagnostics(adata, smoothed, bone, n_pcs, resolution, seed=42):

    log_depth = np.log1p(adata.obs["total_counts"].to_numpy())
    marrow = ~bone
    raw = adata.obsm["X_pca_pr"][:, :n_pcs]
    sm = smoothed[42][:, :n_pcs]
    rows = [{"metric": "R2 log depth ~ PCs (raw), all bins", "value": depth_r2(raw, log_depth)},
            {"metric": "R2 log depth ~ PCs (raw), marrow", "value": depth_r2(raw, log_depth, marrow)},
            {"metric": "R2 log depth ~ PCs (smoothed), all bins", "value": depth_r2(sm, log_depth)},
            {"metric": "R2 log depth ~ PCs (smoothed), marrow", "value": depth_r2(sm, log_depth, marrow)},
            {"metric": "eta2 log depth by raw domain, marrow",
             "value": variance_explained_by_groups(log_depth[marrow], adata.obs["domain_raw"].to_numpy()[marrow])}]
    resid = residualize(smoothed[42], log_depth, marrow)
    resid_labels = np.asarray(compartment_domains(resid, bone, n_pcs=n_pcs, resolution=resolution,
                                                  n_neighbors=N_NEIGHBORS, seed=seed))
    raw_labels = adata.obs["domain_raw"].astype(str).to_numpy()
    j_depth = domain_jaccard(raw_labels[marrow], resid_labels[marrow])
    stab = stability_table.copy()
    stab["jaccard_depth_residualised"] = j_depth.reindex(stab.index)
    stab.loc["bone", "jaccard_depth_residualised"] = 1.0
    stab["depth_sensitive"] = stab["jaccard_depth_residualised"] < MIN_JACCARD
    stab["median_umi"] = pd.Series(adata.obs["total_counts"].to_numpy()).groupby(raw_labels).median().reindex(stab.index).to_numpy()
    diag = pd.DataFrame(rows)
    diag["value"] = diag["value"].round(3)
    
    return diag, stab


depth_table, stability_table = depth_diagnostics(adata, smoothed_by_split, bone, N_PCS, LEIDEN_RESOLUTION)
depth_table.to_csv(TABLES / "04_depth_diagnostics.csv", index=False)
stability_table.to_csv(TABLES / "04_domain_stability.csv")
adata.uns["domain_stability"] = {"domain": stability_table.index.tolist(),
                                 **{k: stability_table[k].tolist() for k in stability_table.columns}}
print(depth_table.to_string(index=False))
print()
print(stability_table[["n_bins", "median_jaccard", "stability", "jaccard_depth_residualised",
                       "depth_sensitive", "median_umi"]].round(2).to_string())


# %% [markdown]
# ## 6 · UMAP and spatial domain plots
#
# UMAP is computed on the smoothed embedding for display only. `marrow_unstable` is drawn in grey.
#
# **Note**: Spatial plots use coordinates only; the image overlay is in Step 02.

# %%
def plot_umap_and_spatial_clusters(adata, figures, seed=42):
    
    sc.pp.neighbors(adata, n_neighbors=N_NEIGHBORS, use_rep="X_pca_smoothed", random_state=seed, transformer="sklearn")
    sc.tl.umap(adata, random_state=seed)
    categories = list(adata.obs["leiden"].cat.categories)
    cmap = plt.get_cmap("tab10")
    palette = {c: ("0.75" if c == "marrow_unstable" else cmap(i % 10)) for i, c in enumerate(categories)}
    colors = [palette[c] for c in adata.obs["leiden"].astype(str)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    xy = adata.obsm["X_umap"]
    axes[0].scatter(xy[:, 0], xy[:, 1], c=colors, s=4, rasterized=True)
    axes[0].set(xlabel="UMAP 1", ylabel="UMAP 2", title="Domains (smoothed expression)")
    spatial = adata.obsm["spatial"]
    axes[1].scatter(spatial[:, 0], spatial[:, 1], c=colors, s=5, rasterized=True)
    axes[1].invert_yaxis()
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].set(xlabel="Image X (pixels)", ylabel="Image Y (pixels)", title="Domains in space")
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=6, markerfacecolor=palette[c],
                      markeredgecolor="none", label=f"{c} ({(adata.obs['leiden'] == c).sum():,})") for c in categories]
    fig.legend(handles=handles, title="Domain", loc="center right", bbox_to_anchor=(1.12, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "04_umap_spatial_clusters.png", dpi=180, bbox_inches="tight")
    plt.show()


plot_umap_and_spatial_clusters(adata, FIGURES)


# %% [markdown]
# ## 7 · Export domain sizes and processing metadata

# %%
def export_cluster_summary(adata, tables, n_hvg, n_pcs, leiden_resolution, seed):
    
    summary = adata.obs["leiden"].value_counts().rename_axis("leiden").reset_index(name="n_bins")
    summary["fraction"] = summary["n_bins"] / adata.n_obs
    summary.to_csv(tables / "04_cluster_sizes.csv", index=False)
    adata.uns["clustering_pipeline"] = {
        "input": "results/adata/03_normalized.h5ad",
        "hvg_count": int(n_hvg),
        "pca_source": "Pearson residuals of counts_train; smoothed over 2 grid rings within compartment",
        "design": "bone = one domain from H&E segmentation; marrow clustered with Leiden on an exact kNN graph",
        "split_seeds": list(SPLIT_SEEDS),
        "resolution_selection": "max mean share of marrow bins in domains with median Jaccard >= 0.5 across splits",
        "min_median_jaccard": MIN_JACCARD,
        "n_pcs": int(n_pcs),
        "n_neighbors": int(N_NEIGHBORS),
        "leiden_resolution": float(leiden_resolution),
        "leiden_flavor": "igraph",
        "random_seed": int(seed),
        "qc_filters_applied": False,
    }
    print(summary.to_string(index=False))
    return summary


summary = export_cluster_summary(adata, TABLES, n_hvg, N_PCS, LEIDEN_RESOLUTION, SEED)


# %% [markdown]
# ## 8 · Save and verify clustered AnnData
#
# Save the clustering results as an AnnData file, then reload it to verify that PCA, UMAP, Leiden clusters, spatial coordinates, and original raw counts are correctly preserved for downstream analysis.

# %%
def save_and_verify_clusters(adata, output, root):
    
    output.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output)
    check = sc.read_h5ad(output)
    assert check.shape == adata.shape
    assert check.obs_names.equals(adata.obs_names)
    assert check.var_names.equals(adata.var_names)
    assert np.array_equal(check.obsm["spatial"], adata.obsm["spatial"])
    assert np.allclose(check.obsm["X_pca"], adata.obsm["X_pca"])
    assert np.allclose(check.obsm["X_umap"], adata.obsm["X_umap"])
    assert check.obs["leiden"].equals(adata.obs["leiden"])
    assert "domain_stability" in check.uns and "domain_raw" in check.obs
    assert (root / "results/adata/04_split_embeddings.npz").is_file()
    assert "counts" in check.layers and sparse.issparse(check.layers["counts"])
    assert np.array_equal(check.layers["counts"].data, adata.layers["counts"].data)
    assert "connectivities" in check.obsp and "distances" in check.obsp
    print("PASS — 04_clustering completed")
    print("AnnData:", check.shape)
    print("HVGs:", int(check.var["highly_variable"].sum()))
    print("Leiden clusters:", check.obs["leiden"].nunique())
    print("Output:", output.relative_to(root))
    
    return check

check = save_and_verify_clusters(adata, OUTPUT, ROOT)

# %% [markdown]
# ## Next: 05. Spatial Analysis
#
# In `05_spatial_analysis.ipynb`, the domains are examined on the square-grid neighbour graph.
#
# **Input**: results/adata/04_clustered.h5ad
