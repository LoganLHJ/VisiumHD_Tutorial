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
# # 06 · Domain markers on held-out counts (spatial-block pseudobulk)
#
# **Goal**: Find genes that distinguish each reproducible domain from its surroundings, using only the held-out `counts_test` half.
#
# **Input**: results/adata/05_spatial.h5ad
#
# **Output**: results/adata/06_markers.h5ad, `06_marker_statistics_all.csv`, `06_marker_shortlist.csv`, `06_marker_summary.csv`, `06_null_calibration.csv`, figures
#
# **Why not a per-bin Wilcoxon test.** Bone bins hold about 16 test counts each, so almost every gene is detected in under 10% of them; a per-bin test with a detection-rate filter cannot find bone markers even when they are 30-fold enriched. Bins are also spatially dependent, so per-bin p-values are far too small.

# %% [markdown]
# ## 1. Imports and paths

# %%
from pathlib import Path
from importlib.metadata import version
import sys
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
import matplotlib.pyplot as plt


def setup_marker_paths():

    root = next((p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / "results/adata/05_spatial.h5ad").exists()), None)
    
    if root is None:
        raise FileNotFoundError("Run Step 05 first: results/adata/05_spatial.h5ad not found")
    
    INPUT = root / "results/adata/05_spatial.h5ad"
    OUTPUT = root / "results/adata/06_markers.h5ad"
    FIG = root / "results/figures"
    TAB = root / "results/tables"
    for p in (OUTPUT.parent, FIG, TAB):
        p.mkdir(parents=True, exist_ok=True)
    SEED = 42
    np.random.seed(SEED)
    print("Python:", sys.executable)
    print("Scanpy:", version("scanpy"), "AnnData:", version("anndata"))
    print("Project root:", root)
    
    return root, INPUT, OUTPUT, FIG, TAB, SEED

ROOT, INPUT, OUTPUT, FIG, TAB, SEED = setup_marker_paths()
sys.path.insert(0, str(ROOT / "src"))
from visium_methods import spatial_blocks, paired_block_pseudobulk, contrast_reference


# %% [markdown]
# ## 2. Load and validate spatial analysis results
#
# Load the AnnData file from Step 05 and verify that Leiden clusters, spatial neighbor graphs, and raw counts are preserved. Summarize the number of bins in each cluster and save the results as a CSV file.

# %%
def load_and_validate_spatial(input_path, table_dir):
    
    adata = sc.read_h5ad(input_path)
    assert "leiden" in adata.obs and "spatial" in adata.obsm
    assert "counts_test" in adata.layers, "Run the updated 03_normalization.ipynb (count splitting) first"
    assert "domain_stability" in adata.uns, "Run the updated 04_clustering.ipynb first"
    adata.obs["leiden"] = adata.obs["leiden"].astype("category")
    cluster_sizes = adata.obs["leiden"].value_counts().reindex(adata.obs["leiden"].cat.categories)
    cluster_sizes.rename_axis("leiden").reset_index(name="n_bins").to_csv(table_dir / "06_cluster_sizes.csv", index=False)
    print("AnnData:", adata.shape, "Domains:", cluster_sizes.to_dict())
    print("Marker tests use the held-out counts_test layer (not used for clustering)")
    return adata, cluster_sizes

adata, cluster_sizes = load_and_validate_spatial(INPUT, TAB)

# %% [markdown]
# ## 3 · Paired spatial-block pseudobulk test
#
# The section is cut into square blocks of 8 × 8 bins (448 µm). In every block that holds at least 3 bins of the domain **and** at least 3 bins of its comparison group, the test counts of each side are summed. For each gene and block, the domain's count is compared with what its share of the block's library predicts (`n × Lg / (Lg + Lr)`).
#
# - **Depth-proof**: the expected value of that residual is exactly zero when the gene is not enriched, whatever the depth, so shallow bone and deep marrow are compared fairly.
# - **Local contrast**: each domain is compared with its own surroundings inside the same block, so gradients across the section cancel.
# - **Right comparison group** (`contrast_reference`): bone is compared with marrow; a marrow domain is compared with the **other marrow** bins only. If bone were in the comparison group, any marrow program would look specific to the domain when it only marks "marrow, not bone" (in Revision 2 this inflated, for example, the vascular program of marrow_0).
# - **Blocks are the replicates**: the test is a score test with a cluster-robust variance (blocks = clusters), so variation between blocks (overdispersion, spatial dependence at scales under 448 µm) enters the standard error.
# - **Screening rule**: BH-adjusted p < 0.05 **and** pooled log2 fold change ≥ 1, among genes with ≥ 30 test counts in the paired blocks (a filter that ignores the direction of change). Markers are ranked by fold change.
# - **Not tested**: `marrow_unstable` (not a domain), and any domain with fewer than 8 usable blocks (reported as *not testable* rather than as "no markers").

# %%
BLOCK_SIZE = 8
MIN_BINS = 3
MIN_BLOCKS = 8
MIN_TOTAL_COUNT = 30
MAX_PADJ = 0.05
MIN_LOG2FC = 1.0


def test_all_domains(adata):

    counts = adata.layers["counts_test"]
    labels = adata.obs["leiden"].astype(str).to_numpy()
    blocks = spatial_blocks(adata.obs["array_row"], adata.obs["array_col"], BLOCK_SIZE)
    stability = pd.DataFrame(adata.uns["domain_stability"]).set_index("domain")
    frames, summary = [], []
    for d in adata.obs["leiden"].cat.categories:

        row = {"domain": d, "n_bins": int((labels == d).sum()),
               "stability": stability["stability"].get(d, "merged unstable domains")}
        
        if d == "marrow_unstable":
            row.update(status="not tested (merged unstable domains)")
            summary.append(row)
            continue

        res = paired_block_pseudobulk(counts, labels, blocks, d, min_bins=MIN_BINS, min_blocks=MIN_BLOCKS,
                                      min_total_count=MIN_TOTAL_COUNT, gene_names=adata.var_names.to_numpy(),
                                      reference=contrast_reference(labels, d))
        
        if res.empty:
            row.update(status="not testable", reason=res.attrs["reason"], n_blocks=res.attrs["n_blocks"])
            summary.append(row)
            continue
        
        res.insert(0, "domain", d)
        frames.append(res)
        hits = res[(res["padj"] < MAX_PADJ) & (res["log2fc_pooled"] >= MIN_LOG2FC)]
        row.update(status="tested", n_blocks=int(res.attrs["n_blocks"]), n_genes_tested=len(res),
                   n_markers=len(hits), top_markers=";".join(hits["gene"].head(8)))
        summary.append(row)
        
    return pd.concat(frames, ignore_index=True), pd.DataFrame(summary), blocks


markers, marker_summary, blocks = test_all_domains(adata)
shortlist = markers[(markers["padj"] < MAX_PADJ) & (markers["log2fc_pooled"] >= MIN_LOG2FC)]
markers.to_csv(TAB / "06_marker_statistics_all.csv", index=False)
shortlist.to_csv(TAB / "06_marker_shortlist.csv", index=False)
marker_summary.to_csv(TAB / "06_marker_summary.csv", index=False)
print(marker_summary.drop(columns=[c for c in ("reason",) if c in marker_summary]).to_string(index=False))


# %% [markdown]
# ## 4 · Null calibration of the test
#
# A test is only as good as its behaviour when nothing is there. Marrow bins are given **random** fake-domain labels (sizes matching the tested marrow domains, two repeats each), and also a contiguous circular **patch** of marrow is labelled as a fake domain (spatially coherent, like a real domain). The same test is run. A calibrated test gives about 5% of genes with p < 0.05 and no markers under the screening rule. This table is produced on every run, so a change to the method that breaks calibration is visible.

# %%
def null_calibration(adata, marker_summary, blocks, seed=42):

    rng = np.random.default_rng(seed)
    counts = adata.layers["counts_test"]
    bone = adata.obs["compartment"].to_numpy() == "bone"
    marrow_idx = np.flatnonzero(~bone)
    rows_ = adata.obs["array_row"].to_numpy()
    cols_ = adata.obs["array_col"].to_numpy()
    tested = marker_summary.loc[(marker_summary["status"] == "tested") & (marker_summary["domain"] != "bone"), "n_bins"]
    sizes = sorted(set(int(s) for s in tested))
    out = []

    def run(fake, kind, size):

        res = paired_block_pseudobulk(counts, fake, blocks, "fake", min_bins=MIN_BINS, min_blocks=MIN_BLOCKS,
                                      min_total_count=MIN_TOTAL_COUNT, gene_names=adata.var_names.to_numpy(),
                                      reference=contrast_reference(fake, "fake"))
        if res.empty:

            return
        
        out.append({"null": kind, "n_bins": size, "n_genes_tested": len(res),
                    "frac_p_lt_0_05": round(float((res["pval"] < 0.05).mean()), 3),
                    "frac_p_lt_0_01": round(float((res["pval"] < 0.01).mean()), 3),
                    "false_markers": int(((res["padj"] < MAX_PADJ) & (res["log2fc_pooled"] >= MIN_LOG2FC)).sum())})

    for size in sizes:
        for _ in range(2):
            fake = np.where(bone, "bone", "other").astype(object)
            fake[rng.choice(marrow_idx, size, replace=False)] = "fake"
            run(fake, "random bins", size)

    for _ in range(2):
        centre = marrow_idx[rng.integers(len(marrow_idx))]
        patch = ((rows_ - rows_[centre]) ** 2 + (cols_ - cols_[centre]) ** 2 < 15 ** 2) & ~bone
        fake = np.where(bone, "bone", "other").astype(object)
        fake[patch] = "fake"
        run(fake, "contiguous patch", int(patch.sum()))
        
    return pd.DataFrame(out)


calibration = null_calibration(adata, marker_summary, blocks)
calibration.to_csv(TAB / "06_null_calibration.csv", index=False)
print(calibration.to_string(index=False))
if len(calibration) and calibration["false_markers"].max() > 0:
    print("WARNING: the screening rule produced markers under a null; treat the shortlist with extra caution.")


# %% [markdown]
# ## 5 · Marker heatmap on held-out pseudobulk
#
# For the top markers of each tested domain, pooled log2 CPM of the **test counts** per domain is shown, centred per gene. Using pooled counts (not per-bin normalised values) avoids inflating shallow bone bins.

# %%
def plot_marker_heatmap(adata, shortlist, figure_dir, top_n=6):

    if shortlist.empty:
        print("No markers pass the screening rule; heatmap skipped. Inspect 06_marker_statistics_all.csv.")
        return
    
    genes = list(dict.fromkeys(shortlist.groupby("domain", sort=False).head(top_n)["gene"]))
    domains = [d for d in adata.obs["leiden"].cat.categories if d != "marrow_unstable"]
    counts = adata.layers["counts_test"]
    labels = adata.obs["leiden"].astype(str).to_numpy()
    gidx = adata.var_names.get_indexer(genes)
    mat = []
    for d in domains:
        m = labels == d
        lib = counts[m].sum()
        mat.append(np.log2((np.asarray(counts[m][:, gidx].sum(axis=0)).ravel() + 0.5) / lib * 1e6))

    mat = np.array(mat)
    mat = mat - mat.mean(axis=0)
    fig, ax = plt.subplots(figsize=(max(8, len(genes) * 0.35), 0.5 * len(domains) + 2))
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4)
    ax.set_xticks(range(len(genes)), genes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(domains)), domains)
    ax.set_title("Top held-out markers: pooled log2 CPM per domain, centred per gene")
    fig.colorbar(im, ax=ax, shrink=0.8, label="log2 CPM − gene mean")
    fig.tight_layout()
    fig.savefig(figure_dir / "06_marker_heatmap.png", dpi=170, bbox_inches="tight")
    plt.show()

plot_marker_heatmap(adata, shortlist, FIG)


# %% [markdown]
# ## 6 · Spatial maps of the leading marker per domain
#
# Display only: each bin's count of the gene per 10,000 counts (all counts), smoothed over one grid ring so that sparse counts are visible.

# %%
def plot_leading_markers(adata, shortlist, figure_dir):

    lead = shortlist.groupby("domain", sort=False).head(1)
    if lead.empty:
        print("No markers to map")
        return
    
    from visium_methods import grid_adjacency, smooth_embedding
    A = grid_adjacency(adata.obs["array_row"], adata.obs["array_col"])
    counts = adata.layers["counts"]
    total = np.asarray(counts.sum(axis=1)).ravel()
    xy = adata.obsm["spatial"]
    n = len(lead)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
    for ax, (_, row) in zip(axes[0], lead.iterrows()):
        y = np.asarray(counts[:, adata.var_names.get_loc(row["gene"])].todense()).ravel()
        num = smooth_embedding(y[:, None], A, 1).ravel()
        den = smooth_embedding(total[:, None], A, 1).ravel()
        val = np.log1p(num / np.maximum(den, 1) * 1e4)
        p = ax.scatter(xy[:, 0], xy[:, 1], c=val, s=3, cmap="magma", linewidths=0, rasterized=True)
        ax.invert_yaxis(); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{row['gene']} ({row['domain']}, log2FC {row['log2fc_pooled']:.1f})")
        fig.colorbar(p, ax=ax, fraction=0.045)
        
    fig.tight_layout()
    fig.savefig(figure_dir / "06_leading_marker_spatial.png", dpi=150, bbox_inches="tight")
    plt.show()

plot_leading_markers(adata, shortlist, FIG)


# %% [markdown]
# ## 7 · Save and verify marker analysis results

# %%
def save_and_verify_markers(adata, output_path, table_dir, root):

    adata.uns["step06_settings"] = {
        "method": "paired spatial-block pseudobulk; cluster-robust score test",
        "comparison_group": "bone vs marrow; marrow domain vs other marrow (contrast_reference)",
        "input_layer": "counts_test (count splitting)",
        "block_size_bins": BLOCK_SIZE, "min_bins_per_side": MIN_BINS, "min_blocks": MIN_BLOCKS,
        "min_total_count": MIN_TOTAL_COUNT, "max_padj": MAX_PADJ, "min_log2fc": MIN_LOG2FC,
        "ranking": "pooled log2 fold change",
    }
    adata.uns["marker_summary"] = {k: marker_summary[k].astype(str).tolist() for k in marker_summary.columns}
    adata.write_h5ad(output_path, compression="gzip")
    check = sc.read_h5ad(output_path)
    assert check.shape == adata.shape
    assert check.obs["leiden"].equals(adata.obs["leiden"])
    assert "counts_test" in check.layers and "step06_settings" in check.uns
    for name in ("06_marker_statistics_all.csv", "06_marker_shortlist.csv", "06_marker_summary.csv", "06_null_calibration.csv"):
        assert (table_dir / name).exists(), name
        
    print("PASS — 06_marker_analysis completed")
    print("Domains tested:", int((marker_summary["status"] == "tested").sum()), "of", len(marker_summary))
    print("Shortlisted markers:", len(shortlist))
    print("Output:", output_path.relative_to(root))

save_and_verify_markers(adata, OUTPUT, TAB, ROOT)

# %% [markdown]
# ## Next: 07. Biological Annotation
#
# In `07_biological_annotation.ipynb`, curated gene programs are tested per domain with the same held-out pseudobulk design.
#
# **Input:** `results/adata/06_markers.h5ad`
