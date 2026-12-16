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
# # 08 · Robustness and QC Sensitivity Checks
#
# **Goal**: Assess the robustness of clustering results and their sensitivity to QC thresholds and alternative clustering resolutions.
#
# **Input**: results/adata/07_annotated.h5ad
#
# **Output**: results/adata/08_robustness.h5ad, robustness summary tables, and figures.
#
# **Note**: This is a diagnostic analysis, not biological validation. No QC filtering is applied to the original dataset, and the existing Leiden clusters and provisional annotations are preserved. Results remain exploratory.

# %% [markdown]
# ## 1. Imports and paths

# %%
from pathlib import Path
from importlib.metadata import version
import sys
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from scipy import sparse, stats
from sklearn.metrics import adjusted_rand_score

def setup_robustness_paths():
    
    ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "results/adata/07_annotated.h5ad").exists()), None)
    if ROOT is None:
        raise FileNotFoundError("Run 07_biological_annotation first; missing results/adata/07_annotated.h5ad")
    INPUT = ROOT / "results/adata/07_annotated.h5ad"
    OUTPUT = ROOT / "results/adata/08_robustness.h5ad"
    TAB = ROOT / "results/tables"
    FIG = ROOT / "results/figures"
    for p in (OUTPUT.parent, TAB, FIG): p.mkdir(parents=True, exist_ok=True)
    SEED = 42
    rng = np.random.default_rng(SEED)
    print("Python:", sys.executable)
    print("Scanpy:", version("scanpy"), "Project:", ROOT)

    return ROOT, INPUT, OUTPUT, TAB, FIG, SEED, rng

ROOT, INPUT, OUTPUT, TAB, FIG, SEED, rng = setup_robustness_paths()


# %% [markdown]
# ## 2. Load and verify data integrity
#
# Load the annotated AnnData from Step 07 and verify its dimensions, spatial coordinates, expression and spatial neighbor graphs, raw count layer, QC metrics, and provisional annotations.
#
# Preserve the original Leiden cluster labels for comparison during robustness checks. Report the dataset dimensions, number of clusters, and spatial graph connections.

# %%
def load_and_validate_annotations(input_path):
    
    adata = sc.read_h5ad(input_path)
    assert adata.n_obs > 0 and adata.n_vars > 0
    assert 'leiden' in adata.obs and 'spatial' in adata.obsm
    assert 'counts' in adata.layers and sparse.issparse(adata.layers['counts'])
    assert all((k in adata.obsp for k in ('connectivities', 'distances', 'spatial_connectivities', 'spatial_distances')))
    assert all((k in adata.obs for k in ('total_counts', 'n_genes_by_counts')))
    assert 'provisional_domain_program' in adata.obs
    original_leiden = adata.obs['leiden'].copy()
    clusters = list(adata.obs['leiden'].cat.categories)
    print('Data:', adata.shape, 'Clusters:', len(clusters), 'Spatial edges:', adata.obsp['spatial_connectivities'].nnz)

    return adata, original_leiden, clusters

adata, original_leiden, clusters = load_and_validate_annotations(INPUT)


# %% [markdown]
# ## 3. Cluster size imbalance and QC summaries
#
# Summarize cluster sizes and QC metrics (total counts, detected genes, and mitochondrial percentage when available). Export the summary table and cluster size plot.
#
# These results are descriptive and do not establish technical confounding.

# %%
def summarize_cluster_qc(adata, tab_dir, fig_dir):

    qc_cols = ['total_counts', 'n_genes_by_counts']
    if 'pct_counts_mt' in adata.obs and pd.to_numeric(adata.obs['pct_counts_mt'], errors='coerce').notna().any():
        qc_cols.append('pct_counts_mt')

    obs = adata.obs.copy()
    obs['leiden'] = obs['leiden'].astype(str)
    for col in qc_cols:
        obs[col] = pd.to_numeric(obs[col], errors='coerce')

    rows = []
    for cl, frame in obs.groupby('leiden', sort=False):
        row = {'leiden': cl, 'n_bins': len(frame), 'fraction': len(frame) / len(obs)}
        for col in qc_cols:
            v = frame[col].dropna()
            row[f'{col}_median'] = float(v.median()) if len(v) else np.nan
            row[f'{col}_q25'] = float(v.quantile(0.25)) if len(v) else np.nan
            row[f'{col}_q75'] = float(v.quantile(0.75)) if len(v) else np.nan
        rows.append(row)

    cluster_qc = pd.DataFrame(rows).sort_values('n_bins', ascending=False)
    cluster_qc.to_csv(tab_dir / '08_cluster_qc_summary.csv', index=False)
    print(cluster_qc.head(10).to_string(index=False))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(cluster_qc['leiden'], cluster_qc['n_bins'])
    ax.set(xlabel='Leiden cluster', ylabel='Number of 56 µm bins', title='Domain sizes')
    ax.tick_params(axis='x', rotation=90)
    fig.tight_layout()
    fig.savefig(fig_dir / '08_cluster_sizes.png', dpi=170)
    plt.show()
    
    return qc_cols, obs, cluster_qc

qc_cols, obs, cluster_qc = summarize_cluster_qc(adata, TAB, FIG)

# %% [markdown]
# ## 4. QC association with cluster assignments
#
# Use Kruskal–Wallis tests to assess differences in QC metrics across Leiden clusters. Report approximate effect sizes and visualize QC distributions using boxplots.
#
# Export the results to 08_qc_cluster_associations.csv and 08_qc_by_cluster.png.
#
# These analyses are exploratory; spatial dependence limits the interpretation of p-values.

# %%
def analyze_qc_cluster_associations(obs, qc_cols, clusters, tab_dir, fig_dir):

    association = []
    for col in qc_cols:
        groups = [g[col].dropna().to_numpy(dtype=float) for _, g in obs.groupby('leiden', sort=False)]
        groups = [v for v in groups if len(v)]
        if len(groups) >= 2 and len(np.unique(np.concatenate(groups))) > 1:
            h, p = stats.kruskal(*groups)
            n = sum(map(len, groups))
            k = len(groups)
            eps2 = float(np.clip((h - k + 1) / max(1, n - k), 0, 1))

        else:
            h, p, eps2 = (np.nan, np.nan, np.nan)

        association.append({'qc_metric': col, 'kruskal_H': h, 'nominal_p': p, 'epsilon_squared_approx': eps2, 'note': 'exploratory; bins spatially dependent'})
        
    qc_tests = pd.DataFrame(association)
    qc_tests.to_csv(tab_dir / '08_qc_cluster_associations.csv', index=False)
    print(qc_tests.to_string(index=False))
    fig, axes = plt.subplots(1, len(qc_cols), figsize=(max(8, 5 * len(qc_cols)), 5), squeeze=False)
    for ax, col in zip(axes[0], qc_cols):
        data = [obs.loc[obs['leiden'] == cl, col].dropna().to_numpy() for cl in clusters]
        ax.boxplot(data, showfliers=False, tick_labels=clusters)
        ax.set(title=col, xlabel='Leiden', ylabel=col)
        ax.tick_params(axis='x', rotation=90, labelsize=7)
    fig.suptitle('QC distributions by original cluster (outliers hidden)')
    fig.tight_layout()
    fig.savefig(fig_dir / '08_qc_by_cluster.png', dpi=170)
    plt.show()
    
    return qc_tests

qc_tests = analyze_qc_cluster_associations(obs, qc_cols, clusters, TAB, FIG)

# %% [markdown]
# ## 5 · Sensitivity of the domains to each analysis choice
#
# The ten split embeddings saved by Step 04 are reused. For each variant, one choice is changed and the domains are rebuilt on every split. Two numbers are reported:
#
# - **ARI across splits** (marrow bins, mean ± SD over 45 split pairs): is the variant itself reproducible?
# - **ARI vs pipeline** (split 42, marrow bins): how much does the choice change the reported domains? Compare with the split-to-split ARI of the pipeline, which is the level of change caused by sampling noise alone.
#
# Variants: pipeline; no smoothing; smoothing across compartments (bone signal allowed into marrow); 10 PCs instead of 30; depth-residualised embedding; Leiden seeds 0, 1, 2 on split 42.

# %%
sys.path.insert(0, str(ROOT / "src"))
from visium_methods import (grid_adjacency, smooth_embedding, compartment_domains, residualize,
                            pairwise_ari)


def analyze_clustering_sensitivity(adata, tab_dir, fig_dir, seed=42):

    settings = adata.uns["clustering_pipeline"]
    res, n_pcs = float(settings["leiden_resolution"]), int(settings["n_pcs"])
    data = np.load(ROOT / "results/adata/04_split_embeddings.npz")
    seeds = [int(s) for s in data["seeds"]]
    pcs = {s: data[f"pcs_{s}"] for s in seeds}
    bone = adata.obs["compartment"].to_numpy() == "bone"
    marrow = ~bone
    rows_, cols_ = adata.obs["array_row"].to_numpy(), adata.obs["array_col"].to_numpy()
    A_in, A_all = grid_adjacency(rows_, cols_, groups=bone), grid_adjacency(rows_, cols_)
    log_depth = np.log1p(adata.obs["total_counts"].to_numpy())

    def emb(variant, s):
        if variant == "no smoothing":
            return pcs[s]
        
        if variant == "smoothing across compartments":
            return smooth_embedding(pcs[s], A_all, 2)
        
        e = smooth_embedding(pcs[s], A_in, 2)
        return residualize(e, log_depth, marrow) if variant == "depth-residualised" else e

    def labels(variant, s, k=n_pcs, rseed=seed):
        return np.asarray(compartment_domains(emb(variant, s), bone, n_pcs=k, resolution=res, seed=rseed))[marrow]

    pipeline = {s: labels("pipeline", s) for s in seeds}
    assert (pipeline[42] == adata.obs["domain_raw"].astype(str).to_numpy()[marrow]).all(), "Rebuilt labels differ from Step 04"
    out = []
    for name in ("pipeline", "no smoothing", "smoothing across compartments", "10 PCs", "depth-residualised"):
        labs = pipeline if name == "pipeline" else {
            s: labels("pipeline", s, k=10) if name == "10 PCs" else labels(name, s) for s in seeds}
        ari = pairwise_ari(labs.values())
        out.append({"variant": name, "ARI_across_splits_mean": ari.mean(), "ARI_across_splits_sd": ari.std(),
                    "ARI_vs_pipeline_split42": adjusted_rand_score(pipeline[42], labs[42]),
                    "n_marrow_domains_split42": len(set(labs[42]))})
        print(f"  {name}: done")

    seeds_ari = pairwise_ari([labels("pipeline", 42, rseed=r) for r in (0, 1, 2)])
    out.append({"variant": "Leiden seed 0/1/2 (split 42)", "ARI_across_splits_mean": seeds_ari.mean(),
                "ARI_across_splits_sd": seeds_ari.std(), "ARI_vs_pipeline_split42": np.nan,
                "n_marrow_domains_split42": np.nan})
    table = pd.DataFrame(out).round(3)
    noise = pairwise_ari([pipeline[42], *[pipeline[s] for s in seeds if s != 42]])[:len(seeds) - 1].mean()
    table["reference_split_to_split_ARI_vs_split42"] = round(float(noise), 3)
    table["resolution"] = res
    table.to_csv(tab_dir / "08_clustering_stability.csv", index=False)
    print(table.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    t = table.iloc[::-1]
    ax.barh(t["variant"], t["ARI_across_splits_mean"], xerr=t["ARI_across_splits_sd"], color="#3b5ba5", alpha=0.85,
            label="ARI across splits")
    ax.scatter(t["ARI_vs_pipeline_split42"], t["variant"], color="crimson", zorder=3, label="ARI vs pipeline (split 42)")
    ax.axvline(noise, color="crimson", ls="--", lw=1, label="split-to-split ARI (noise level)")
    ax.set(xlim=(0, 1), xlabel="Adjusted Rand index (marrow bins)", title=f"Domain sensitivity (resolution {res})")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "08_clustering_stability.png", dpi=170)
    plt.show()

    return list(table["variant"]), table

RESOLUTIONS, stability = analyze_clustering_sensitivity(adata, TAB, FIG, SEED)
print("\nPer-domain stability from Step 04:")
print(pd.DataFrame(adata.uns["domain_stability"]).set_index("domain").round(2).to_string())

# %% [markdown]
# ## 5b · Count-splitting model, block size and two other domain methods
#
# Four further checks, each changing one assumption of the pipeline:
#
# 1. **Negative-binomial data thinning.** Binomial thinning gives independent halves only for Poisson counts; these counts are overdispersed, so the halves stay correlated and some double dipping remains. NB data thinning (Neufeld, Dharamshi, Gao & Witten 2024) splits each count with a Beta-distributed share that depends on the gene's NB size, which gives independent halves for NB counts. The whole domain step is rerun on an NB split, each interpreted domain is matched to its best-overlapping NB domain, and its label program is retested on the NB test half.
# 2. **Block size** of the pseudobulk test: 4, 8 (pipeline), 12 and 16 bins (224–896 µm). For each, the label programs are retested and the random-label null is rerun.
# 3. **BANKSY-style features** (Singhal et al. 2024): each bin's own PCs plus its neighbourhood mean as a separate block (λ = 0.8, no azimuthal gradients), in place of the pipeline's averaging, clustered with the same Leiden settings on all ten splits.
# 4. **Consensus clustering** (Monti et al. 2003): the pipeline's marrow labels from 10 splits × 3 Leiden seeds are combined in a co-assignment matrix and cut by average linkage into as many clusters as the pipeline's raw marrow domains. Each bin gets a certainty (how often it falls with its consensus cluster).

# %%
from visium_methods import (split_counts, estimate_nb_size, pearson_pca, banksy_features, consensus_labels,
                            spatial_blocks, paired_block_pseudobulk, contrast_reference, program_counts,
                            domain_jaccard)

settings = adata.uns["clustering_pipeline"]
RES, NPC = float(settings["leiden_resolution"]), int(settings["n_pcs"])
bone = adata.obs["compartment"].to_numpy() == "bone"
marrow = ~bone
rows_, cols_ = adata.obs["array_row"].to_numpy(), adata.obs["array_col"].to_numpy()
A_in, A_all = grid_adjacency(rows_, cols_, groups=bone), grid_adjacency(rows_, cols_)
pipeline_raw = adata.obs["domain_raw"].astype(str).to_numpy()
annotation = pd.read_csv(TAB / "07_provisional_domain_annotations.csv")
coverage = pd.read_csv(TAB / "07_program_gene_coverage.csv")
PROGRAMS = {r.program: r.present.split(";") for r in coverage.itertuples() if r.scored}
LABEL_PROGRAMS = {r.domain: [p for p in str(r.provisional_label).split(" + ") if p in PROGRAMS]
                  for r in annotation.itertuples() if not str(r.provisional_label).startswith("Not interpreted")}
settings06 = adata.uns["step06_settings"]


def program_test(test_counts, labels, domain, program, block):

    P, names, _ = program_counts(test_counts, adata.var_names, {program: PROGRAMS[program]})
    res = paired_block_pseudobulk(P, labels, spatial_blocks(rows_, cols_, block), domain,
                                  min_bins=settings06["min_bins_per_side"], min_blocks=settings06["min_blocks"],
                                  min_total_count=0, gene_names=np.array(names),
                                  totals=np.asarray(test_counts.sum(axis=1)).ravel(),
                                  reference=contrast_reference(labels, domain))
    
    return None if res.empty else res.iloc[0]


def supported(r):
    return r is not None and r["padj"] < 0.05 and r["log2fc_pooled"] >= 0.58


def nb_thinning_check():

    counts = adata.layers["counts"]
    size = estimate_nb_size(counts)
    expressed = np.asarray((counts > 0).sum(axis=0)).ravel() >= 50
    train, test = split_counts(counts, seed=42, method="nb", nb_size=size)
    pcs, *_ = pearson_pca(train, n_comps=50)
    nb_labels = np.asarray(compartment_domains(smooth_embedding(pcs, A_in, 2), bone, n_pcs=NPC, resolution=RES))
    j = domain_jaccard(pipeline_raw[marrow], nb_labels[marrow])
    rows = []
    for d, programs in LABEL_PROGRAMS.items():
        if d == "bone":
            match, jac = "bone", 1.0
            
        else:
            m = pipeline_raw == d
            match = pd.Series(nb_labels[m]).value_counts().index[0]
            jac = float(j.get(d, np.nan))

        for prog in programs:
            r = program_test(test, nb_labels, match, prog, settings06["block_size_bins"])
            rows.append({"domain": d, "nb_domain": match, "jaccard_with_pipeline": jac, "program": prog,
                         "log2fc_nb_split": None if r is None else r["log2fc_pooled"],
                         "padj_nb_split": None if r is None else r["padj"], "supported_nb_split": supported(r)})
            
    table = pd.DataFrame(rows)
    summary = {"median_nb_size_expressed_genes": float(np.median(size[expressed])),
               "frac_expressed_genes_size_below_10": float((size[expressed] < 10).mean()),
               "ARI_marrow_pipeline_vs_nb_split": float(adjusted_rand_score(pipeline_raw[marrow], nb_labels[marrow]))}
    
    return table, summary


def block_size_check(blocks=(4, 8, 12, 16), seed=42):

    test = adata.layers["counts_test"]
    labels = adata.obs["leiden"].astype(str).to_numpy()
    rng_ = np.random.default_rng(seed)
    rows, calib = [], []
    for b in blocks:
        for d, programs in LABEL_PROGRAMS.items():
            for prog in programs:
                r = program_test(test, labels, d, prog, b)
                rows.append({"block_bins": b, "block_um": b * 56, "domain": d, "program": prog,
                             "n_blocks": None if r is None else int(r["n_blocks"]),
                             "log2fc": None if r is None else r["log2fc_pooled"],
                             "padj": None if r is None else r["padj"], "supported": supported(r)})
                
        fake = np.where(bone, "bone", "other").astype(object)
        fake[rng_.choice(np.flatnonzero(marrow), int((labels == "marrow_1").sum()), replace=False)] = "fake"
        res = paired_block_pseudobulk(test, fake, spatial_blocks(rows_, cols_, b), "fake",
                                      min_total_count=30, gene_names=adata.var_names.to_numpy(),
                                      reference=contrast_reference(fake, "fake"))
        calib.append({"block_bins": b, "null_frac_p_lt_0_05": float((res["pval"] < 0.05).mean()) if len(res) else None,
                      "null_false_markers": int(((res["padj"] < 0.05) & (res["log2fc_pooled"] >= 1)).sum()) if len(res) else None})
        
    return pd.DataFrame(rows), pd.DataFrame(calib)


def other_domain_methods():

    data = np.load(ROOT / "results/adata/04_split_embeddings.npz")
    seeds = [int(s) for s in data["seeds"]]
    pcs = {s: data[f"pcs_{s}"][:, :NPC] for s in seeds}
    banksy = {s: np.asarray(compartment_domains(banksy_features(pcs[s], A_all), bone, n_pcs=2 * NPC,
                                                resolution=RES))[marrow] for s in seeds}
    runs = [np.asarray(compartment_domains(smooth_embedding(data[f"pcs_{s}"], A_in, 2), bone, n_pcs=NPC,
                                           resolution=RES, seed=r))[marrow] for s in seeds for r in (0, 1, 2)]
    k = len(set(pipeline_raw[marrow]))
    cons, certainty = consensus_labels(runs, k)
    cons_named = np.array([f"marrow_{c}" for c in cons])
    pipe_m = pipeline_raw[marrow]
    jb, jc = domain_jaccard(pipe_m, banksy[42]), domain_jaccard(pipe_m, cons_named)
    interpreted = [d for d in LABEL_PROGRAMS if d != "bone"]
    rows = [{"method": "pipeline (smoothed PCA + Leiden)",
             "ARI_vs_pipeline_split42": 1.0,
             "ARI_across_splits": pairwise_ari([np.asarray(compartment_domains(smooth_embedding(data[f"pcs_{s}"], A_in, 2), bone, n_pcs=NPC, resolution=RES))[marrow] for s in seeds]).mean(),
             **{f"jaccard_{d}": 1.0 for d in interpreted}},
            {"method": "BANKSY-style (lambda 0.8)", "ARI_vs_pipeline_split42": adjusted_rand_score(pipe_m, banksy[42]),
             "ARI_across_splits": pairwise_ari(banksy.values()).mean(),
             **{f"jaccard_{d}": float(jb.get(d, np.nan)) for d in interpreted}},
            {"method": f"consensus (10 splits x 3 seeds, k={k})", "ARI_vs_pipeline_split42": adjusted_rand_score(pipe_m, cons_named),
             "ARI_across_splits": np.nan, **{f"jaccard_{d}": float(jc.get(d, np.nan)) for d in interpreted}}]
    cert = pd.Series(certainty).groupby(pipe_m).mean().rename("mean_consensus_certainty")
    labels_for_plot = {"Pipeline (split 42)": pipe_m, "BANKSY-style (split 42)": banksy[42], "Consensus": cons_named}
    
    return pd.DataFrame(rows), cert, labels_for_plot


nb_table, nb_summary = nb_thinning_check()
block_table, block_calib = block_size_check()
method_table, certainty_by_domain, method_labels = other_domain_methods()
nb_table.to_csv(TAB / "08_nb_thinning_check.csv", index=False)
pd.DataFrame([nb_summary]).to_csv(TAB / "08_nb_thinning_summary.csv", index=False)
block_table.to_csv(TAB / "08_block_size_sensitivity.csv", index=False)
block_calib.to_csv(TAB / "08_block_size_null.csv", index=False)
method_table.to_csv(TAB / "08_domain_method_comparison.csv", index=False)
certainty_by_domain.to_csv(TAB / "08_consensus_certainty.csv")
print("NB thinning:", {k: round(v, 3) for k, v in nb_summary.items()})
print(nb_table.round(3).to_string(index=False))
print("\nBlock size:")
print(block_table.round(3).to_string(index=False))
print(block_calib.round(3).to_string(index=False))
print("\nOther domain methods:")
print(method_table.round(3).to_string(index=False))
print(certainty_by_domain.round(3).to_string())

xy = adata.obsm["spatial"][marrow]
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, (title, lab) in zip(axes, method_labels.items()):
    codes, names = pd.factorize(pd.Series(lab))
    ax.scatter(xy[:, 0], xy[:, 1], c=codes, cmap="tab10", vmin=0, vmax=9, s=3, linewidths=0, rasterized=True)
    ax.invert_yaxis(); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title)
fig.suptitle("Marrow domains by method (bone bins omitted)")
fig.tight_layout()
fig.savefig(FIG / "08_domain_method_comparison.png", dpi=150)
plt.show()

# %% [markdown]
# ## 6 · Spatial continuity: within-domain edge fraction
#
# Fraction of grid edges joining bins with the same label, compared with randomly shuffled labels. **Descriptive only**: the domains were built from a spatially smoothed embedding, so high continuity is partly guaranteed by construction, and shuffled labels ignore spatial dependence.

# %%
def analyze_spatial_continuity(adata, original_leiden, tab_dir, fig_dir, rng):
    
    W = adata.obsp['spatial_connectivities'].tocsr()
    W = W.maximum(W.T).tocsr()
    W.setdiag(0)
    W.eliminate_zeros()
    r, col = sparse.triu(W, k=1).nonzero()
    assert len(r) > 0, 'No spatial edges found'
    code = original_leiden.cat.codes.to_numpy()
    observed = float(np.mean(code[r] == code[col]))
    N_PERMS = 100
    null = np.empty(N_PERMS, dtype=float)
    for i in range(N_PERMS):
        shuffled = rng.permutation(code)
        null[i] = np.mean(shuffled[r] == shuffled[col])

    spatial_summary = pd.DataFrame([{'n_undirected_edges': len(r), 'within_cluster_fraction': observed, 'shuffled_mean': float(null.mean()), 'shuffled_sd': float(null.std(ddof=1)), 'n_shuffles': N_PERMS, 'interpretation': 'descriptive; shuffled labels ignore spatial dependence'}])
    spatial_summary.to_csv(tab_dir / '08_spatial_continuity.csv', index=False)
    print(spatial_summary.to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(null, bins=20, alpha=0.7, label='Shuffled labels')
    ax.axvline(observed, color='crimson', lw=2, label='Observed')
    ax.set(xlabel='Fraction of same-cluster spatial edges', ylabel='Count', title='Spatial continuity: descriptive shuffled-label reference')
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / '08_spatial_continuity.png', dpi=170)
    plt.show()

    return N_PERMS, spatial_summary

N_PERMS, spatial_summary = analyze_spatial_continuity(adata, original_leiden, TAB, FIG, rng)

# %% [markdown]
# ## 7. Exploratory QC threshold sensitivity (without filtering)
#
# Estimate bin retention across Leiden clusters under illustrative QC thresholds. Export a summary table and plot.
#
# No filtering or reclustering is performed.

# %%
def evaluate_hypothetical_qc_retention(obs, qc_cols, clusters, tab_dir, fig_dir):

    MIN_COUNTS = 100
    MIN_GENES = 50
    MAX_PCT_MT = 25.0
    mask = (obs['total_counts'].to_numpy() >= MIN_COUNTS) & (obs['n_genes_by_counts'].to_numpy() >= MIN_GENES)
    mt_used = 'pct_counts_mt' in qc_cols
    if mt_used:
        mt = obs['pct_counts_mt'].to_numpy(dtype=float)
        mask &= np.isfinite(mt) & (mt <= MAX_PCT_MT)

    retention = []
    for cl in clusters:
        idx = obs['leiden'].to_numpy() == cl
        retention.append({'leiden': cl, 'n_bins': int(idx.sum()), 'would_retain': int(mask[idx].sum()), 'would_retain_fraction': float(mask[idx].mean())})
    retention_df = pd.DataFrame(retention)
    retention_df.to_csv(tab_dir / '08_hypothetical_qc_retention.csv', index=False)
    print('Illustrative thresholds:', {'min_counts': MIN_COUNTS, 'min_genes': MIN_GENES, 'max_pct_mt': MAX_PCT_MT if mt_used else 'not available'})
    print('Would retain:', int(mask.sum()), '/', len(mask), 'bins. NO FILTERING APPLIED.')
    print(retention_df.sort_values('would_retain_fraction').head(10).to_string(index=False))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(retention_df['leiden'], retention_df['would_retain_fraction'])
    ax.set(xlabel='Leiden cluster', ylabel='Hypothetical retention fraction', ylim=(0, 1.02), title='Illustrative QC thresholds — not applied')
    ax.tick_params(axis='x', rotation=90)
    fig.tight_layout()
    fig.savefig(fig_dir / '08_hypothetical_qc_retention.png', dpi=170)
    plt.show()
    
    return retention_df

retention_df = evaluate_hypothetical_qc_retention(obs, qc_cols, clusters, TAB, FIG)

# %% [markdown]
# ## 8. Save and reload validation
#
# Save the robustness results and processing settings to 08_robustness.h5ad, then reload the file to verify data integrity.
#
# Confirm that the original Leiden labels, spatial graphs, raw counts, and provisional annotations are preserved.
#
# These checks are diagnostic and do not validate biological cell identities.

# %%
def save_and_verify_robustness(adata, original_leiden, resolutions, seed, n_perms, output_path, tab_dir, fig_dir, root):
    
    assert adata.obs['leiden'].equals(original_leiden), 'Original cluster labels changed'
    adata.uns['step08_settings'] = {'diagnostic_only': True, 'qc_filters_applied': False, 'stability_settings': resolutions, 'seed': seed, 'spatial_shuffles': n_perms, 'spatial_null_calibrated': False, 'image_registration_verified': False}
    adata.write_h5ad(output_path, compression='gzip')
    check = sc.read_h5ad(output_path)
    assert check.shape == adata.shape
    assert check.obs['leiden'].equals(original_leiden)
    assert np.array_equal(check.obsm['spatial'], adata.obsm['spatial'])
    assert all((k in check.obsp for k in ('connectivities', 'distances', 'spatial_connectivities', 'spatial_distances')))
    assert 'counts' in check.layers and sparse.issparse(check.layers['counts'])
    assert 'provisional_domain_program' in check.obs
    assert 'step08_settings' in check.uns
    assert (tab_dir / '08_clustering_stability.csv').exists()
    assert (fig_dir / '08_clustering_stability.png').exists()
    print('PASS — 08_robustness_checks completed')
    print('AnnData:', check.shape)
    print('Original Leiden clusters:', check.obs['leiden'].nunique())
    print('Stability settings:', len(resolutions))
    print('Output:', output_path.relative_to(root))

    return check

check = save_and_verify_robustness(adata, original_leiden, RESOLUTIONS, SEED, N_PERMS, OUTPUT, TAB, FIG, ROOT)

# %% [markdown]
# ## Next: 09. Replication
#
# In `09_replication.ipynb`, the reproducible domains and their associated biological programs are evaluated in independent sections (HD-01, HD-03, and HD-04) of the same GEO series (GSE342703) using the same analysis pipeline.
#
# **Input**: results/adata/07_annotated.h5ad, Step 06–07 tables, and additional section data.