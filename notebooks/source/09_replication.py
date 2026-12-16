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
# # 09 · Replication in the other sections of GSE342703
#
# **Goal**: Check whether the HD-02 domains and their programs reappear in the other sections of the same GEO series (HD-01, HD-03, HD-04). With one section, every result is descriptive; replication in independent sections is the minimum before calling a domain biological.
#
# **Input**: results/adata/07_annotated.h5ad, Step 06–07 tables, and for each extra section the same three files as HD-02 in `data/`:
#
# ```text
# data/GSM9936741_HD-01_filtered_feature_bc_matrix.h5   (+ _tissue_positions.parquet, _tissue_hires_image.png)
# data/GSM9936743_HD-03_...
# data/GSM9936744_HD-04_...
# ```
#
# **Output**: `09_replication_sections.csv`, `09_replication_domains.csv`, `09_replication_summary.csv`, correlation heatmaps
#
# **If a section's files are missing, it is skipped and recorded as "data not present"; the notebook still passes**, so the automated pipeline runs with HD-02 alone.
#
# **Logic**
#
# 1. **Same code, same parameters.** Each section goes through the Step 02–04 functions (`src/section_pipeline.py`) with HD-02's resolution, PCs and smoothing: H&E segmentation → removal of failed-capture blocks → count split → Pearson-residual PCA → compartment-aware smoothing → Leiden → per-domain stability across 5 count splits. A section is skipped, with the reason recorded, if its bin size differs from 56 µm, its bin footprints fall outside its H&E image, more than half its bins are in failed-capture blocks, or its histology label fails the Step 02 depth checks.
# 2. **Domain matching.** For each section, pooled log2 CPM per domain is computed on the held-out half, over a fixed gene set (the 50 most enriched genes of each interpreted HD-02 domain, from Step 06). Bone is paired with bone (both defined by histology). Marrow domains are matched by reciprocal best correlation of profiles **centred across the marrow domains of each section**; centring within marrow removes depth/probe differences between sections and prevents a lone marrow domain (whose profile would only mean "not bone") from matching anything. An HD-02 marrow domain is **replicated** when its best match is reciprocal, r ≥ 0.5, and the query domain is not unstable; with fewer than two reproducible marrow domains in a section, marrow matching is reported as *not assessable*.
# 3. **Program replication.** For each matched pair, the HD-02 label program(s) are tested in the query domain with the Step 07 test (held-out counts, paired spatial blocks). The program is **replicated** when it is supported there (padj < 0.05, log2FC ≥ 0.58).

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


def setup_replication_paths():

    root = next((p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / "results/adata/07_annotated.h5ad").exists()), None)
    if root is None:
        raise FileNotFoundError("Run Steps 01-08 first: results/adata/07_annotated.h5ad not found")
    fig_dir, table_dir = root / "results/figures", root / "results/tables"

    for p in (fig_dir, table_dir):
        p.mkdir(parents=True, exist_ok=True)

    return root, root / "results/adata/07_annotated.h5ad", fig_dir, table_dir


ROOT, INPUT, FIG, TAB = setup_replication_paths()
sys.path.insert(0, str(ROOT / "src"))
from visium_methods import spatial_blocks, paired_block_pseudobulk, program_counts, contrast_reference
from section_pipeline import (section_files, load_section, bin_size_um, histology_compartments,
                              section_domains, pooled_log_cpm, match_domains)
print("Python:", sys.executable)
print("Scanpy:", version("scanpy"), "Project:", ROOT)

# %% [markdown]
# ## 2 · Reference: HD-02 domains, gene set and programs

# %%
SECTIONS = {"HD-01": "GSM9936741_HD-01", "HD-03": "GSM9936743_HD-03", "HD-04": "GSM9936744_HD-04"}
REPLICATION_SPLITS = (42, 7, 123, 1, 2)
TOP_GENES_PER_DOMAIN = 50
MIN_R = 0.5
MAX_PADJ, MIN_PROGRAM_LOG2FC = 0.05, 0.58

ref = sc.read_h5ad(INPUT)
settings = ref.uns["clustering_pipeline"]
settings06 = ref.uns["step06_settings"]
annotation = pd.read_csv(TAB / "07_provisional_domain_annotations.csv")
interpreted = annotation[~annotation["provisional_label"].str.startswith(("Not interpreted",))]["domain"].tolist()
markers = pd.read_csv(TAB / "06_marker_statistics_all.csv")
gene_set = list(dict.fromkeys(
    markers[(markers["domain"].isin(interpreted)) & (markers["log2fc_pooled"] > 0)]
    .sort_values("robust_t", ascending=False).groupby("domain").head(TOP_GENES_PER_DOMAIN)["gene"]))

coverage = pd.read_csv(TAB / "07_program_gene_coverage.csv")
PROGRAMS = {r.program: r.present.split(";") for r in coverage.itertuples() if r.scored}
label_programs = {r.domain: [p for p in str(r.provisional_label).split(" + ") if p in PROGRAMS]
                  for r in annotation.itertuples() if r.domain in interpreted}

ref_labels = ref.obs["leiden"].astype(str).to_numpy()
ref_profile = pooled_log_cpm(ref.layers["counts_test"], ref_labels, ref.var_names, gene_set, interpreted)
print("Interpreted HD-02 domains:", interpreted)
print("Label programs:", label_programs)
print("Matching gene set:", len(gene_set), "genes")
print("Resolution / PCs:", settings["leiden_resolution"], settings["n_pcs"])

# %% [markdown]
# ## 3 · Process each available section with the HD-02 pipeline

# %%
def test_program_in_domain(adata, labels, test_counts, domain, program):

    genes = [g for g in PROGRAMS[program] if g in adata.var_names]
    P, names, _ = program_counts(test_counts, adata.var_names, {program: genes})
    if not names:
        return None
    
    blocks = spatial_blocks(adata.obs["array_row"], adata.obs["array_col"], settings06["block_size_bins"])
    res = paired_block_pseudobulk(P, labels, blocks, domain, min_bins=settings06["min_bins_per_side"],
                                  min_blocks=settings06["min_blocks"], min_total_count=0, gene_names=np.array(names),
                                  totals=np.asarray(test_counts.sum(axis=1)).ravel(),
                                  reference=contrast_reference(labels, domain))
    
    return None if res.empty else res.iloc[0]


section_rows, domain_rows, correlations = [], [], {}
for name, prefix in SECTIONS.items():

    files = section_files(ROOT / "data", prefix)
    row = {"section": name, "prefix": prefix}
    if not all(p.is_file() for p in files.values()):
        row["status"] = "data not present"
        row["missing"] = ";".join(p.name for p in files.values() if not p.is_file())
        section_rows.append(row)
        print(f"{name}: data not present, skipped")
        continue

    adata = load_section(files)
    size = bin_size_um(adata)
    if size != 56:
        row.update(status="skipped", reason=f"bin size {size} µm, HD-02 uses 56 µm")
        section_rows.append(row)
        continue

    bone, keep, checks = histology_compartments(adata, files["image"])
    row.update(checks)
    if bone is None or not checks.get("passed", False):
        if not checks.get("footprints_inside_image", True):
            reason = "bin footprints fall outside the H&E image (coordinates and image not aligned)"

        elif bone is None:
            reason = "more than half of the bins are in failed-capture blocks"

        else:
            reason = "histology label failed the Step 02 depth checks"

        row.update(status="skipped", reason=reason)
        section_rows.append(row)
        print(f"{name}: skipped — {reason}")
        continue

    adata, bone = adata[keep].copy(), bone[keep]
    labels, stab, test = section_domains(adata, bone, settings["leiden_resolution"], settings["n_pcs"],
                                         REPLICATION_SPLITS)
    domains = [d for d in pd.unique(labels) if d != "marrow_unstable"]
    common = [g for g in gene_set if g in adata.var_names]
    q_profile = pooled_log_cpm(test, labels, adata.var_names, common, domains)
    matches, corr = match_domains(ref_profile[common], q_profile, min_r=MIN_R)
    correlations[name] = corr
    for m in matches.itertuples():

        q_stab = stab.loc[m.best_query_domain, "stability"] if m.best_query_domain in stab.index else "none"
        replicated = m.replicated and q_stab != "unstable"
        for program in label_programs.get(m.reference_domain, []):
            
            res = test_program_in_domain(adata, labels, test, m.best_query_domain, program) if replicated else None
            domain_rows.append({"section": name, "reference_domain": m.reference_domain,
                                "query_domain": m.best_query_domain, "query_stability": q_stab, "r": m.r,
                                "reciprocal": m.reciprocal, "domain_replicated": replicated, "match_note": m.note,
                                "program": program,
                                "program_log2fc": None if res is None else res["log2fc_pooled"],
                                "program_padj": None if res is None else res["padj"],
                                "program_replicated": bool(res is not None and res["padj"] < MAX_PADJ
                                                           and res["log2fc_pooled"] >= MIN_PROGRAM_LOG2FC)})
    row.update(status="processed", n_domains=len(domains), genes_matched=len(common),
               query_domains=";".join(f"{d}:{stab.loc[d, 'stability']}" for d in stab.index))
    section_rows.append(row)
    print(f"{name}: processed; domains {stab['stability'].to_dict()}")

sections = pd.DataFrame(section_rows)
sections.to_csv(TAB / "09_replication_sections.csv", index=False)
print(sections.to_string(index=False))

# %% [markdown]
# ## 4 · Replication summary

# %%
domain_table = pd.DataFrame(domain_rows, columns=["section", "reference_domain", "query_domain", "query_stability",
                                                  "r", "reciprocal", "domain_replicated", "match_note", "program",
                                                  "program_log2fc", "program_padj", "program_replicated"])
domain_table.to_csv(TAB / "09_replication_domains.csv", index=False)
n_processed = int((sections["status"] == "processed").sum())
summary = pd.DataFrame([{
    "reference_domain": d,
    "label": annotation.set_index("domain").loc[d, "provisional_label"],
    "sections_processed": n_processed,
    "domain_replicated_in": int(domain_table[domain_table["reference_domain"] == d]
                                .drop_duplicates("section")["domain_replicated"].sum()),
    "program_replicated_in": int(domain_table[domain_table["reference_domain"] == d]
                                 .groupby("section")["program_replicated"].all().sum()),
} for d in interpreted])
summary.to_csv(TAB / "09_replication_summary.csv", index=False)
print(summary.to_string(index=False))
if n_processed == 0:
    print("\nNo extra section was available, so nothing is replicated yet. Download HD-01/HD-03/HD-04 from GEO "
          "GSE342703 into data/ (file names above) and rerun this notebook or the pipeline.")

for name, corr in correlations.items():
    if corr.empty:
        continue
    
    fig, ax = plt.subplots(figsize=(1.2 * corr.shape[1] + 3, 0.6 * corr.shape[0] + 2))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(corr.shape[1]), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(corr.shape[0]), corr.index)
    ax.set(xlabel=f"{name} domains", ylabel="HD-02 domains", title=f"Marrow-centred profile correlation: HD-02 vs {name}")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIG / f"09_replication_correlation_{name}.png", dpi=150, bbox_inches="tight")
    plt.show()

assert (TAB / "09_replication_summary.csv").exists()
print("PASS — 09_replication completed")

# %% [markdown]
# ## Next: 10. Deconvolution
#
# In `10_deconvolution.ipynb`, the cellular composition of 56-µm spatial bins is explored using reference-free topic modeling and, when a single-cell reference is available, reference-based deconvolution.
#
# **Input**: results/adata/07_annotated.h5ad, and optionally a single-cell reference in `data/reference/`.