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
# # 10 · Deconvolution of 56-µm bins
#
# **Goal**: Estimate which cell-type-like components make up each bin. At 56 µm a bin holds several cells, so the domains of Step 04 are mixtures; deconvolution says what they are mixtures *of*.
#
# **Input**: results/adata/07_annotated.h5ad; optionally a single-cell reference in `data/reference/` (see Section 6)
#
# **Output**: `10_topic_selection.csv`, `10_topics.csv`, `10_topic_proportions.csv`, `10_topic_by_domain.csv`, figures; with a reference also `10_reference_*.csv`
#
# **Two routes**
#
# 1. **Reference-free (always runs).** A topic model (latent Dirichlet allocation) on counts, the approach of STdeconvolve (Miller et al., *Nat Commun* 2022): each bin is a mixture of K topics, each topic a distribution over genes. No external data is needed, which matters here because only the 56-µm bins are public and no matched single-cell reference is bundled.
# 2. **Reference-based (runs when a reference is supplied).** Cell-type signatures from a single-cell reference, and non-negative least squares (NNLS) of each bin's expression on them.
#
# **How K is chosen (data-driven, not a default).** Topic proportions are fitted on `counts_train`; the held-out log-likelihood per count is scored on the independent `counts_test` of the same bins. The K with the highest held-out likelihood is used. Topics are then named by the curated programs of Step 07 they enrich, and their reproducibility is checked by refitting with another seed.

# %% [markdown]
# ## 1 · Imports and paths

# %%
from pathlib import Path
from importlib.metadata import version
import sys
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from scipy import sparse


def setup_paths():

    root = next((p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / "results/adata/07_annotated.h5ad").exists()), None)
    if root is None:
        raise FileNotFoundError("Run Steps 01-07 first: results/adata/07_annotated.h5ad not found")
    fig, tab = root / "results/figures", root / "results/tables"
    
    for p in (fig, tab):
        p.mkdir(parents=True, exist_ok=True)

    return root, root / "results/adata/07_annotated.h5ad", fig, tab


ROOT, INPUT, FIG, TAB = setup_paths()
sys.path.insert(0, str(ROOT / "src"))
from deconvolution import (choose_k, fit_lda, match_topics, topic_program_scores, top_genes,
                           reference_signatures, nnls_deconvolve)
from visium_methods import grid_adjacency, smooth_embedding
print("Python:", sys.executable)
print("Scanpy:", version("scanpy"), "Project:", ROOT)


# %% [markdown]
# ## 2 · Load data and choose the genes
#
# The model uses the 2,000 genes the pipeline already selected by Pearson residual variance on the training half (Step 03), so gene selection does not look at the test half.

# %%
def load_data(input_path):
    
    adata = sc.read_h5ad(input_path)
    assert "counts_train" in adata.layers and "counts_test" in adata.layers
    genes_mask = adata.var["highly_variable_pr"].to_numpy()
    genes = adata.var_names[genes_mask]
    train = adata.layers["counts_train"].tocsr()[:, genes_mask]
    test = adata.layers["counts_test"].tocsr()[:, genes_mask]
    has_train = np.asarray(train.sum(axis=1)).ravel() > 0
    both = has_train & (np.asarray(test.sum(axis=1)).ravel() > 0)
    print(f"Genes: {len(genes)}; bins with training counts: {has_train.sum()}; with both halves (for K choice): {both.sum()}")
    return adata, genes, train, test, has_train, both


adata, genes, train, test, has_train, both = load_data(INPUT)


# %% [markdown]
# ## 3 · Choose K by held-out likelihood

# %%
def select_topic_number(train, test, both, tab, fig_dir, k_grid=(2, 4, 6, 8, 10)):
    
    selection, fits = choose_k(train[both], test[both], ks=k_grid)
    best_k = int(selection.loc[selection["K"] > 1].sort_values("heldout_loglik_per_count", ascending=False).iloc[0]["K"])
    selection["chosen"] = selection["K"] == best_k
    selection.to_csv(tab / "10_topic_selection.csv", index=False)
    print(selection.round(4).to_string(index=False))
    print("Chosen K:", best_k)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(selection["K"], selection["heldout_loglik_per_count"], marker="o", color="#3b5ba5")
    ax.axvline(best_k, color="crimson", ls="--", lw=1)
    ax.set(xlabel="Number of topics K", ylabel="Held-out log-likelihood per count",
           title=f"Topic number chosen on held-out counts (K = {best_k})")
    fig.tight_layout()
    fig.savefig(fig_dir / "10_topic_selection.png", dpi=150)
    plt.show()
    return best_k, selection


best_k, selection = select_topic_number(train, test, both, TAB, FIG)


# %% [markdown]
# ## 4 · Fit the chosen model, check reproducibility and name the topics
#
# The model at the chosen K is refitted on all bins with training counts. A second fit with another seed is matched topic by topic; a topic whose gene distribution correlates below 0.8 with its match is flagged *unstable*. A topic is named after the program whose gene mass it enriches most, if that enrichment is at least 2-fold (log2 ≥ 1); otherwise it is *unnamed* and described by its top genes.

# %%
def fit_and_annotate_topics(adata, genes, train, has_train, best_k, tab):

    coverage = pd.read_csv(tab / "07_program_gene_coverage.csv")
    PROGRAMS = {r.program: r.present.split(";") for r in coverage.itertuples() if r.scored}

    _, theta_fit, beta = fit_lda(train[has_train], best_k, seed=0)
    _, _, beta_alt = fit_lda(train[has_train], best_k, seed=1)
    order, match_r = match_topics(beta, beta_alt)
    scores = topic_program_scores(beta, genes, PROGRAMS)
    topics = pd.DataFrame({
        "topic": scores.index,
        "best_program": scores.idxmax(axis=1).to_numpy(),
        "program_log2_enrichment": scores.max(axis=1).round(2).to_numpy(),
        "seed_reproducibility_r": np.round(match_r, 3),
        "top_genes": top_genes(beta, genes),
    })
    topics["name"] = np.where(topics["program_log2_enrichment"] >= 1, topics["best_program"], "unnamed")
    topics["stable"] = topics["seed_reproducibility_r"] >= 0.8
    theta = np.full((adata.n_obs, best_k), np.nan)
    theta[has_train] = theta_fit
    topics["mean_proportion"] = np.nanmean(theta, axis=0).round(3)
    bone_fraction = adata.obs["bone_fraction"].to_numpy()
    topics["corr_with_bone_fraction"] = [np.round(np.corrcoef(theta[has_train, k], bone_fraction[has_train])[0, 1], 2)
                                         for k in range(best_k)]
    topics.to_csv(tab / "10_topics.csv", index=False)
    print(topics.drop(columns="best_program").to_string(index=False))
    scores.round(2).to_csv(tab / "10_topic_program_scores.csv")

    return topics, theta

topics, theta = fit_and_annotate_topics(adata, genes, train, has_train, best_k, TAB)


# %% [markdown]
# ## 5 · Topics in space and by domain

# %%
def save_topic_results(adata, topics, theta, best_k, tab, fig_dir):

    labels = [f"{t} · {n}" for t, n in zip(topics["topic"], topics["name"])]
    prop = pd.DataFrame(theta, index=adata.obs_names, columns=topics["topic"])
    prop.round(4).to_csv(tab / "10_topic_proportions.csv")
    by_domain = prop.groupby(adata.obs["leiden"].astype(str).to_numpy()).mean()
    by_domain.columns = labels
    by_domain.round(3).to_csv(tab / "10_topic_by_domain.csv")
    print(by_domain.round(2).to_string())

    xy = adata.obsm["spatial"]
    ncol = min(best_k, 4)
    nrow = int(np.ceil(best_k / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.4 * nrow), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        if k >= best_k:
            ax.axis("off")
            continue

        sc_ = ax.scatter(xy[:, 0], xy[:, 1], c=theta[:, k], s=2, cmap="magma", vmin=0, vmax=1, linewidths=0, rasterized=True)
        ax.invert_yaxis(); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(labels[k], fontsize=10)

    fig.colorbar(sc_, ax=axes.ravel().tolist(), shrink=0.6, label="Topic proportion")
    fig.savefig(fig_dir / "10_topic_spatial.png", dpi=150, bbox_inches="tight")
    plt.show()

    fig, ax = plt.subplots(figsize=(1.3 * best_k + 3, 0.5 * len(by_domain) + 2))
    im = ax.imshow(by_domain.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(best_k), labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(by_domain)), by_domain.index)
    for i in range(by_domain.shape[0]):
        for j in range(by_domain.shape[1]):
            ax.text(j, i, f"{by_domain.iat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if by_domain.iat[i, j] < 0.5 else "black")
            
    ax.set_title("Mean topic proportion per domain")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "10_topic_by_domain.png", dpi=150, bbox_inches="tight")
    plt.show()

    return by_domain

by_domain = save_topic_results(adata, topics, theta, best_k, TAB, FIG)


# %% [markdown]
# ## 6 · Reference-based deconvolution (when a reference is supplied)
#
# Put one AnnData file in `data/reference/` (e.g. a human bone marrow or subchondral bone scRNA-seq atlas), with **raw counts** in `layers['counts']` or `X`, gene symbols as `var_names`, and cell types in the `obs` column named below. Each bin's counts are smoothed over one ring of grid neighbours within its compartment (to reduce sampling noise), turned into gene frequencies and decomposed by NNLS on the reference's per-cell-type mean profiles over the shared genes. Without a reference this section is skipped and says so.

# %%
def run_reference_deconvolution(adata, genes, root, tab, reference_celltype_col="cell_type"):

    ref_files = sorted((root / "data/reference").glob("*.h5ad")) if (root / "data/reference").exists() else []
    if not ref_files:
        msg = "skipped: no single-cell reference (.h5ad) in data/reference/"
        pd.DataFrame([{"status": msg}]).to_csv(tab / "10_reference_status.csv", index=False)
        print("Reference-based deconvolution", msg)

    else:
        ref = sc.read_h5ad(ref_files[0])
        assert reference_celltype_col in ref.obs, f"Reference needs obs['{reference_celltype_col}']"
        ref_counts = ref.layers["counts"] if "counts" in ref.layers else ref.X
        shared = [g for g in genes if g in set(ref.var_names)]
        sig = reference_signatures(ref_counts, ref.obs[reference_celltype_col].astype(str).to_numpy(),
                                   ref.var_names, shared)
        bone = adata.obs["compartment"].to_numpy() == "bone"
        A = grid_adjacency(adata.obs["array_row"], adata.obs["array_col"], groups=bone)
        counts = adata.layers["counts"].tocsr()[:, adata.var_names.get_indexer(sig.columns)]
        smoothed = sparse.csr_matrix(smooth_embedding(counts.toarray(), A, rings=1))
        props = pd.DataFrame(nnls_deconvolve(smoothed, sig), index=adata.obs_names, columns=sig.index)
        props.round(4).to_csv(tab / "10_reference_proportions.csv")
        ref_by_domain = props.groupby(adata.obs["leiden"].astype(str).to_numpy()).mean()
        ref_by_domain.round(3).to_csv(tab / "10_reference_by_domain.csv")
        pd.DataFrame([{"status": f"ran with {ref_files[0].name}", "cell_types": len(sig), "shared_genes": len(shared)}]
                     ).to_csv(tab / "10_reference_status.csv", index=False)
        print(f"Reference {ref_files[0].name}: {len(sig)} cell types, {len(shared)} shared genes")
        print(ref_by_domain.round(2).to_string())

run_reference_deconvolution(adata, genes, ROOT, TAB)


# %% [markdown]
# ## 7 · Verify outputs

# %%
def verify_outputs(tab, theta, has_train, topics):

    for name in ("10_topic_selection.csv", "10_topics.csv", "10_topic_proportions.csv", "10_topic_by_domain.csv",
                 "10_reference_status.csv"):
        assert (tab / name).exists(), name

    assert np.allclose(np.nansum(theta[has_train], axis=1), 1, atol=1e-6)
    print("PASS — 10_deconvolution completed")
    print("Topics:", dict(zip(topics["topic"], topics["name"])))

verify_outputs(TAB, theta, has_train, topics)


# %% [markdown]
# ## Completion: Spatial Transcriptomics Analysis
#
# The spatial transcriptomics analysis pipeline is complete, covering data preprocessing, spatial domain identification, marker analysis, biological annotation, robustness checks, cross-section replication, and deconvolution.
#
# The resulting spatial domains, gene programs, and estimated cellular compositions provide a framework for exploring the spatial organization of subchondral bone and marrow.
#
# All biological annotations and cell-type-like components remain exploratory and require further independent validation.
#
# **Final outputs**: Processed AnnData files, analysis summary tables, and figures in the `results/` directory.
