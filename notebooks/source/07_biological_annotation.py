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
# # 07 · Exploratory Biological Annotation

# **Goal**: Give each reproducible domain a provisional label from curated gene programs, with a rule that is written down before looking at the result

# **Input**: results/adata/06_markers.h5ad

# **Output**: results/adata/07_annotated.h5ad, `07_program_tests.csv`, `07_program_support.csv`, `07_provisional_domain_annotations.csv`, figures

# **Note**: Labels are hypotheses for spatial-bin domains (several cells per 56-µm bin), not cell-type calls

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


def setup_annotation_paths():

    root = next((p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / "results/adata/06_markers.h5ad").exists()), None)
    
    if root is None:
        raise FileNotFoundError("Run Step 06 first: results/adata/06_markers.h5ad not found")
    
    input_path = root / "results/adata/06_markers.h5ad"
    output_path = root / "results/adata/07_annotated.h5ad"
    fig_dir = root / "results/figures"
    table_dir = root / "results/tables"
    for path in (output_path.parent, fig_dir, table_dir):
        path.mkdir(parents=True, exist_ok=True)

    return root, input_path, output_path, fig_dir, table_dir


ROOT, INPUT, OUTPUT, FIG, TAB = setup_annotation_paths()
SEED = 42
np.random.seed(SEED)
print("Python:", sys.executable)
print("Scanpy:", version("scanpy"), "AnnData:", version("anndata"))
print("Project root:", ROOT)
sys.path.insert(0, str(ROOT / "src"))
from visium_methods import spatial_blocks, paired_block_pseudobulk, program_counts, contrast_reference

# %% [markdown]
# ## 2. Load and validate marker analysis results

# Load the AnnData output from Step 06 and verify that Leiden cluster labels, marker-ranking results, raw counts, and spatial/expression neighbor graphs are available. Preserve the original Leiden cluster IDs for downstream biological annotation. All annotations remain exploratory and do not represent validated cell-type identities

# %%
def load_and_validate_markers(input_path):

    adata = sc.read_h5ad(input_path)
    assert "leiden" in adata.obs and "counts_test" in adata.layers
    assert "step06_settings" in adata.uns and "domain_stability" in adata.uns, "Run Steps 04 and 06 first"
    adata.obs["leiden"] = adata.obs["leiden"].astype("category")

    return adata, list(adata.obs["leiden"].cat.categories)

adata, clusters = load_and_validate_markers(INPUT)
settings06 = adata.uns["step06_settings"]
shortlist = pd.read_csv(TAB / "06_marker_shortlist.csv")
marker_summary = pd.read_csv(TAB / "06_marker_summary.csv")
stability = pd.DataFrame(adata.uns["domain_stability"]).set_index("domain")
print("AnnData:", adata.shape, "Domains:", clusters)

# %% [markdown]
# ## 3 · Candidate programs

# Programs relevant to subchondral bone and marrow, including **osteocytes** (embedded in mineralised matrix, the main cell type of the bone domain) and **osteoclasts**. Genes missing from the probe panel are reported and excluded; a program needs at least two genes

# %%
PROGRAMS = {
    "Osteocyte": ["SOST", "DMP1", "MEPE", "PHEX", "FGF23", "DKK1"],
    "Osteoblast / bone matrix": ["COL1A1", "COL1A2", "SPP1", "IBSP", "BGLAP", "SP7"],
    "Osteoclast": ["CTSK", "ACP5", "MMP9", "DCSTAMP", "OCSTAMP", "CALCR"],
    "Cartilage / chondrocyte": ["COL2A1", "ACAN", "SOX9", "COMP", "COL9A1", "COL11A1"],
    "Fibroblast / stromal": ["DCN", "LUM", "COL3A1", "PDGFRA", "THY1", "FBLN1"],
    "Adipocyte": ["ADIPOQ", "PLIN1", "FABP4", "LPL", "LEP", "CIDEC"],
    "Vascular endothelial": ["PECAM1", "VWF", "KDR", "EMCN", "CDH5", "ESAM"],
    "Perivascular / smooth muscle": ["ACTA2", "TAGLN", "MYH11", "RGS5", "PDGFRB", "MCAM"],
    "Myeloid / macrophage": ["LST1", "TYROBP", "C1QA", "C1QB", "CD68", "CSF1R"],
    "Lymphoid": ["PTPRC", "CD3D", "CD3E", "TRAC", "MS4A1", "CD79A"],
    "Plasma cell": ["IGKC", "IGHG1", "IGHA1", "JCHAIN", "MZB1", "XBP1"],
    "Erythroid": ["HBB", "HBA1", "HBA2", "ALAS2", "GYPA", "SLC4A1"],
}

P, program_names, used_genes = program_counts(adata.layers["counts_test"], adata.var_names, PROGRAMS)
coverage = pd.DataFrame([{"program": p, "n_genes": len(PROGRAMS[p]), "n_present": len(used_genes[p]),
                          "present": ";".join(used_genes[p]),
                          "missing": ";".join(sorted(set(PROGRAMS[p]) - set(used_genes[p]))),
                          "scored": p in program_names} for p in PROGRAMS])
coverage.to_csv(TAB / "07_program_gene_coverage.csv", index=False)
print(coverage.to_string(index=False))

# %% [markdown]
# ## 4 · Test each program per domain (held-out counts)

# Each program's genes are summed into one meta-gene, which goes through **the same paired spatial-block pseudobulk test as Step 06**, on `counts_test`, with library sizes from all genes and the same comparison groups (bone vs marrow; a marrow domain vs the other marrow). This gives each program a fold change versus the domain's surroundings and a p-value, on the count scale, with no per-bin normalisation and no reuse of the clustering counts

# %%
def test_programs(adata, P, program_names):

    labels = adata.obs["leiden"].astype(str).to_numpy()
    blocks = spatial_blocks(adata.obs["array_row"], adata.obs["array_col"], settings06["block_size_bins"])
    totals = np.asarray(adata.layers["counts_test"].sum(axis=1)).ravel()
    frames = []
    for d in clusters:
        if d == "marrow_unstable":
            continue

        res = paired_block_pseudobulk(P, labels, blocks, d, min_bins=settings06["min_bins_per_side"],
                                      min_blocks=settings06["min_blocks"], min_total_count=0,
                                      gene_names=np.array(program_names), totals=totals,
                                      reference=contrast_reference(labels, d))
        if res.empty:
            continue

        res = res.rename(columns={"gene": "program"})
        res.insert(0, "domain", d)
        frames.append(res)

    return pd.concat(frames, ignore_index=True)

program_tests = test_programs(adata, P, program_names)
program_tests.to_csv(TAB / "07_program_tests.csv", index=False)
print(program_tests.groupby("domain", sort=False).head(3)[["domain", "program", "log2fc_pooled", "frac_blocks_up", "padj"]]
      .round(3).to_string(index=False))

# %% [markdown]
# ## 5 · Labelling rule

# Written before the result is read, applied in this order:

# 1. Domain is `marrow_unstable` or has median Jaccard < 0.5 → **Not interpreted (unstable)**
# 2. Domain could not be tested (fewer than 8 usable blocks) → **Not interpreted (too few blocks)**
# 3. A program is *supported* in a domain if
#    - padj < 0.05 and pooled log2 fold change ≥ 0.58 (1.5-fold), **and**
#    - the same holds after removing the program gene with the most counts in that domain (leave-one-out). A summed program can otherwise be carried by one abundant gene that is not specific to the cell type
# 4. No supported program → **Unresolved / mixed**
# 5. Supported programs are ranked by their **robust fold change**, the smaller of the full and the leave-one-out log2 fold change, so a program inflated by one gene does not outrank the others. One supported program, or the top one exceeding the next supported program by ≥ 0.5 log2 units → that program is the label. Otherwise the label names both (**A + B**)
# 6. Reported with the label, not required for it: program genes that are also Step 06 shortlisted markers, the stability class and the `depth_sensitive` flag from Step 04

# The 1.5-fold threshold is lower than the gene-level one (2-fold) because a 56-µm domain mixes several cell types, which dilutes any single program

# %%
MAX_PADJ = 0.05
MIN_PROGRAM_LOG2FC = 0.58
MIN_MARGIN = 0.5


def leave_one_out_tests(adata):

    # Test every program with each of its genes left out once; returns one frame per domain/variant
    variants = {f"{p}|-{g}": [x for x in used_genes[p] if x != g]
                for p in program_names for g in used_genes[p] if len(used_genes[p]) >= 3}
    P_loo, names_loo, _ = program_counts(adata.layers["counts_test"], adata.var_names, variants)

    return test_programs(adata, P_loo, names_loo)


def top_gene_in_domain(adata, domain, genes):

    counts = adata.layers["counts_test"]
    m = (adata.obs["leiden"] == domain).to_numpy()
    sums = np.asarray(counts[m][:, adata.var_names.get_indexer(genes)].sum(axis=0)).ravel()

    return genes[int(np.argmax(sums))]


def is_supported(r):
    return r is not None and r["padj"] < MAX_PADJ and r["log2fc_pooled"] >= MIN_PROGRAM_LOG2FC


def propose_annotations(program_tests, loo_tests):

    rows, support_rows = [], []
    tested = set(program_tests["domain"])
    for d in clusters:
        st = stability["stability"].get(d, "merged unstable domains")
        row = {"domain": d, "n_bins": int((adata.obs["leiden"] == d).sum()), "stability": st,
               "depth_sensitive": bool(stability["depth_sensitive"].get(d, False)) if "depth_sensitive" in stability else False}
        
        if d == "marrow_unstable" or st == "unstable":
            row["provisional_label"] = "Not interpreted (unstable)"
            rows.append(row)
            continue

        if d not in tested:
            row["provisional_label"] = "Not interpreted (too few blocks)"
            rows.append(row)
            continue

        t = program_tests[program_tests["domain"] == d].set_index("program")
        supported = []
        for p in t.index:
            full = t.loc[p]
            top = top_gene_in_domain(adata, d, used_genes[p])
            loo = loo_tests[(loo_tests["domain"] == d) & (loo_tests["program"] == f"{p}|-{top}")]
            loo = loo.iloc[0] if len(loo) else None
            ok = is_supported(full) and is_supported(loo)
            support_rows.append({"domain": d, "program": p, "log2fc": full["log2fc_pooled"], "padj": full["padj"],
                                 "top_gene": top,
                                 "log2fc_without_top_gene": None if loo is None else loo["log2fc_pooled"],
                                 "padj_without_top_gene": None if loo is None else loo["padj"],
                                 "supported": ok})
            robust = float(min(full["log2fc_pooled"], loo["log2fc_pooled"])) if loo is not None else float(full["log2fc_pooled"])
            support_rows[-1]["robust_log2fc"] = robust

            if ok:
                supported.append((p, robust, float(full["padj"])))

        supported.sort(key=lambda x: -x[1])
        if not supported:
            row["provisional_label"] = "Unresolved / mixed"

        else:
            best = supported[0]
            runner = supported[1] if len(supported) > 1 else None
            margin = best[1] - runner[1] if runner else np.inf
            hits = shortlist[(shortlist["domain"] == d) & shortlist["gene"].isin(used_genes[best[0]])]["gene"]
            row.update(label_program=best[0], label_robust_log2fc=best[1], label_padj=best[2],
                       next_supported=runner[0] if runner else None,
                       margin_log2=margin, supporting_marker_genes=";".join(hits))
            row["provisional_label"] = best[0] if margin >= MIN_MARGIN else f"{best[0]} + {runner[0]}"

        rows.append(row)

    return pd.DataFrame(rows), pd.DataFrame(support_rows)

loo_tests = leave_one_out_tests(adata)
annotation, support = propose_annotations(program_tests, loo_tests)
annotation["interpretation"] = "Spatial-bin domain program; not a cell-type call"
annotation.to_csv(TAB / "07_provisional_domain_annotations.csv", index=False)
support.to_csv(TAB / "07_program_support.csv", index=False)
print(support[support["log2fc"] >= MIN_PROGRAM_LOG2FC].round(3).to_string(index=False))
print()
show = [c for c in ("domain", "n_bins", "stability", "depth_sensitive", "provisional_label", "label_robust_log2fc", "margin_log2",
                    "label_padj", "supporting_marker_genes") if c in annotation]
print(annotation[show].round(3).to_string(index=False))

# %% [markdown]
# ## 6 · Program heatmap and spatial map of provisional labels

# %%
def plot_program_heatmap(program_tests, fig_dir):

    mat = program_tests.pivot(index="domain", columns="program", values="log2fc_pooled")
    sig = program_tests.pivot(index="domain", columns="program", values="padj") < MAX_PADJ
    order = [d for d in clusters if d in mat.index]
    mat, sig = mat.loc[order], sig.loc[order]
    fig, ax = plt.subplots(figsize=(12, 0.55 * len(mat) + 2.5))
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if sig.iloc[i, j]:
                ax.text(j, i, "*", ha="center", va="center", fontsize=10)

    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=50, ha="right", fontsize=8)
    ax.set_yticks(range(mat.shape[0]), mat.index)
    ax.set_title("Program enrichment vs surroundings (held-out pseudobulk log2FC; * padj < 0.05)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="log2 fold change")
    fig.tight_layout()
    fig.savefig(fig_dir / "07_program_score_heatmap.png", dpi=170, bbox_inches="tight")
    plt.show()


def plot_provisional_spatial_programs(adata, annotation, fig_dir):

    mapping = dict(zip(annotation["domain"], annotation["provisional_label"]))
    adata.obs["provisional_domain_program"] = pd.Categorical(adata.obs["leiden"].astype(str).map(mapping))
    xy = np.asarray(adata.obsm["spatial"])
    labels = adata.obs["provisional_domain_program"].astype(str).to_numpy()
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, label in enumerate(pd.unique(labels)):
        m = labels == label
        grey = label.startswith("Not interpreted") or label.startswith("Unresolved")
        ax.scatter(xy[m, 0], xy[m, 1], s=3, linewidths=0, color="0.75" if grey else cmap(i % 10),
                   label=f"{label} ({m.sum():,})", rasterized=True)
        
    ax.invert_yaxis(); ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="Image X (pixels)", ylabel="Image Y (pixels)", title="Provisional domain programs")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, markerscale=4)
    fig.tight_layout()
    fig.savefig(fig_dir / "07_provisional_program_spatial.png", dpi=170, bbox_inches="tight")
    plt.show()

plot_program_heatmap(program_tests, FIG)
plot_provisional_spatial_programs(adata, annotation, FIG)

# %% [markdown]
# ## 7. Save and reload validation

# Save the annotated AnnData with processing settings and reload it to verify data integrity, preserved Leiden clusters, spatial graphs, raw counts, and output files

# Annotations remain provisional and do not represent validated cell-type identities

# %%
def save_and_verify_annotations(adata, output_path, table_dir, fig_dir):

    adata.uns["step07_settings"] = {
        "annotation_type": "exploratory_spatial_bin_program",
        "score": "program meta-gene, paired spatial-block pseudobulk on counts_test",
        "max_padj": MAX_PADJ, "min_program_log2fc": MIN_PROGRAM_LOG2FC, "min_margin_log2": MIN_MARGIN,
        "leave_one_out": "program must stay supported without its highest-count gene in the domain",
        "not_cell_type_labels": True,
    }
    adata.write_h5ad(output_path, compression="gzip")
    check = sc.read_h5ad(output_path)
    assert check.shape == adata.shape
    assert check.obs["leiden"].equals(adata.obs["leiden"])
    assert "provisional_domain_program" in check.obs
    assert (table_dir / "07_provisional_domain_annotations.csv").exists()
    assert (fig_dir / "07_program_score_heatmap.png").exists()

    return check

check = save_and_verify_annotations(adata, OUTPUT, TAB, FIG)
print("PASS — 07_biological_annotation completed")
print("Provisional labels:", annotation.set_index("domain")["provisional_label"].to_dict())
print("Output:", OUTPUT.relative_to(ROOT))

# %% [markdown]
# ## Next: 08. Robustness Checks

# In `08_robustness_checks.ipynb`, the domain pipeline is rerun with one choice changed at a time across the ten count splits

# **Input**: results/adata/07_annotated.h5ad