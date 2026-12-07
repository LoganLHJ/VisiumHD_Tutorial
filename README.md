# Visium HD Spatial Transcriptomics Tutorial
An exploratory, reproducible Scanpy/Squidpy workflow for the public GEO dataset [GSM9936742 (HD-02)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9936742), analyzed using 56-µm spatial bins.

This tutorial is intended for researchers getting started with Visium HD spatial transcriptomics. You can run all nine notebooks automatically or explore them interactively in JupyterLab.

**Tested platforms**: The current pipeline (Revision 2, Section 3.2) has been executed end to end on macOS (Apple Silicon; Python 3.11, Conda environment from `environment.yml`) and on Linux (Python 3.13, same pinned scanpy/anndata/squidpy/scikit-learn versions). Windows was verified with Revision 1 only and has not been re-tested since.

> Scope: This is an exploratory bin-level workflow, not single-cell identification. The original GitHub workflow does not perform Tangram mapping or reference-based cell-type deconvolution.


## 1. Dataset and research question
**Source.** HD-02 (GSM9936742) is one of four Visium HD sections (HD-01 to HD-04, GSM9936741–GSM9936744) in GEO series [GSE342703](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE342703), *Spatial transcriptomics reveals microenvironmental heterogeneity in osteoarthritic subchondral bone* (Homo sapiens; platform GPL30173; BioProject PRJNA1508755; submitted 9 August 2026). This repository analyses HD-02 only. The tissue is recorded here as human femoral head. Donor, disease status and sampling region for HD-02 are given in the GEO sample record; check them there before drawing any disease-related conclusion, because this repository does not use or verify them.

**Processing by the data submitters** (read from the H5 file attributes): Space Ranger 3.1.2, Visium HD v1 chemistry, GRCh38 probe-based gene expression, library `Human_HD_82_batch2`. The 56 × 56 µm bins are a custom bin size produced by Space Ranger's `--custom-bin-size` option (barcodes are named `s_056um_<row>_<col>-1`); Space Ranger's default outputs are 2, 8 and 16 µm. The 120 × 120 bins (6.72 mm) cover the whole capture area, and every bin is flagged as under tissue. This repository did not re-bin the data and cannot reproduce the 56-µm binning without the raw Space Ranger outputs.

**Why 56 µm.** The bin size was chosen by the submitters, not here. At 56 µm the bins are shallow (median 139 UMIs) and mix several cells, so the analysis targets tissue domains, not cell types.

**Research question.** *In a single section of human subchondral bone, which tissue domains are reproducible at 56-µm resolution, and which transcriptional programs distinguish the mineralized-bone compartment from the marrow domains?* With one section, answers are descriptive. Step 09 repeats the pipeline on HD-01, HD-03 and HD-04 from the same series when their files are placed in `data/`.


## 2. Workflow overview
| Notebook | Purpose |
| --- | --- |
| `01_data_loading.ipynb` | Load expression data and spatial coordinates |
| `02_quality_control.ipynb` | QC metrics; label bone vs marrow **from the H&E image** (per-bin bone-matrix fraction) and check the label against depth |
| `03_normalization.ipynb` | Log-normalize (display), split counts into train/test halves, Pearson-residual PCA of the training half |
| `04_clustering.ipynb` | Marrow domains on a compartment-aware smoothed PCA; per-domain stability across 10 count splits; resolution chosen by reproducibility; depth diagnostics |
| `05_spatial_analysis.ipynb` | Neighbourhood enrichment on the grid graph; Moran's I on Pearson residuals |
| `06_marker_analysis.ipynb` | Domain markers on held-out counts with a paired spatial-block pseudobulk test, plus a null calibration of the test |
| `07_biological_annotation.ipynb` | Test curated programs (incl. osteocyte, osteoclast) per domain on held-out counts; rule-based provisional labels |
| `08_robustness_checks.ipynb` | Sensitivity of the domains to smoothing, PCs, depth and Leiden seed across the 10 splits; QC summaries |
| `09_replication.ipynb` | Rerun the same pipeline on HD-01/03/04 (if present) and test whether HD-02 domains and programs reappear |

Run notebooks in numerical order. Later steps may depend on files produced by earlier ones. Methods shared across steps are in `src/visium_methods.py` (and `src/section_pipeline.py` for Step 09), so the reported result, its stability checks and its replication run the same code.


## 3. Method revisions and why they were made

### 3.1 Revision 1: depth, double dipping, grid graph
Running a sparsity / row-scale check on HD-02 showed that the original workflow was driven by sequencing depth: the matrix is 99.1% zeros, UMI totals per bin vary with a coefficient of variation of 1.30 (median 139 UMIs), and PC1 of the log-normalized data correlated with log depth at r = 0.75.

Overlaying the bins on the H&E image showed why. Bins with fewer than 50 UMIs sit on mineralized trabecular bone, which holds few cells, while marrow bins carry about ten times more RNA. Depth is strongly spatially structured (Moran's I of log depth = 0.78 on the bin grid). In Revision 1, Step 02 checked this with a label from image brightness alone (Otsu threshold), which agreed with the depth-based label for 87.5% of bins (Cohen's κ = 0.75). Revision 2 makes the image the primary label (Section 3.2). Low depth in this dataset is therefore mostly a tissue compartment, not only technical noise, so neither filtering low-UMI bins (which would delete bone) nor regressing out depth (which would erase biology) is appropriate.

Rows marked † were replaced in Revision 2.

| Step | Original | Revised | Reason |
| --- | --- | --- | --- |
| 02 † | No compartment information | `obs['compartment']`: bone vs marrow from a 2-component Gaussian mixture on log10 UMI; no bins removed | Keep low-depth bone bins and analyse depth as tissue |
| 03–04 | `normalize_total` (10,000) + `log1p`, PCA on Seurat HVGs | Analytic Pearson residuals (theta = 100) on residual-variance HVGs; PCA stored in `obsm['X_pca_pr']` | Rescaling a median of 139 UMIs to 10,000 made PC1 track depth (r = 0.75 → 0.04 after the change) |
| 03, 06 | Markers tested on the same counts used to build the clusters | Count splitting: each count is split into `counts_train` (clustering) and `counts_test` (marker tests) by binomial thinning, p = 0.5 | Avoid double dipping; testing on the clustering counts inflates the number of clusters that appear to have markers |
| 06 † | Markers ranked by test statistic | Ranked by log fold change; must be detected in ≥ 10% of the cluster's bins; `pct_difference` exported | Bins are spatially dependent, so p-values stay optimistic and serve only as a screening filter |
| 05 | Generic 6-nearest-neighbour graph on pixel coordinates | 4-neighbour square-grid graph from `array_row` / `array_col` | On a square grid the 4 diagonal neighbours tie in distance, so kNN-6 picks 2 of them arbitrarily |
| 03–04 † | Leiden at resolution 0.5 on all bins (about 30 clusters) | Compartments recomputed from `counts_train` (`obs['compartment_train']`); bone kept as one domain; marrow clustered on a PCA averaged over 2 rings of grid neighbours, exact kNN graph; resolution chosen from 0.1–0.5 by agreement across three count splits (seeds 42, 7, 123) | The original clusters did not reproduce: rebuilt on independent count splits they agreed with ARI ≈ 0.26. Bone subclusters barely reproduce (ARI about 0.15), so bone is not subdivided |
| 08 † | Leiden resolution changed on one fixed graph | Domains rebuilt on three count splits; agreement reported for the pipeline, marrow bins only, no smoothing, 10 PCs, bone subclustered and Leiden seed | Measures reproducibility against sampling noise, not only parameter sensitivity |

### 3.2 Revision 2: histology label, per-domain stability, pseudobulk markers, replication

A review of Revision 1 found five problems. Each change below answers one of them.

| Problem in Revision 1 | Change | Where |
| --- | --- | --- |
| "Bone" was defined as low depth, so "bone has little RNA" was true by definition | Bone/marrow label from the **H&E image**: eosin colour deconvolution + Otsu threshold gives a pixel mask of bone matrix; each bin's footprint (from a fitted grid, residual 0.008 px) gets a bone fraction; bone if ≥ 0.5. Depth is now only the cross-check (Spearman −0.72, κ = 0.76 with the old depth label) | 02 |
| No bone markers at all: with ~16 held-out counts per bone bin, the per-bin detection rule (≥ 10% of bins) removed *SOST* (log2FC 3.4) and *MEPE*; no osteocyte program existed | **Paired spatial-block pseudobulk test** on held-out counts: 8 × 8-bin blocks; in each block the domain's counts are compared with what its library share predicts (unbiased at any depth); a score test with a cluster-robust variance over blocks. A **null calibration** (random and contiguous fake domains) runs every time: 5.8–8.1% of genes at p < 0.05, zero false markers. Osteocyte and osteoclast programs added; programs tested with the same design | 06, 07 |
| ARI 0.57 hid that small domains did not reproduce; 3 splits gave noisy estimates | **10 count splits**; **per-domain Jaccard** stability (Hennig: < 0.5 unstable, ≥ 0.75 stable); resolution chosen to maximise the share of marrow bins in reproducible domains; unstable domains merged into `marrow_unstable` and not interpreted | 04 |
| "PC1 vs depth r = 0.04" missed depth on other PCs and depth re-entering after smoothing | R² of log depth on all PCs before/after smoothing; **depth-residualised re-clustering** with per-domain Jaccard (`depth_sensitive` flag); smoothing restricted to neighbours in the same compartment | 03, 04, 08 |
| Single section | `09_replication.ipynb` runs the identical pipeline on HD-01/03/04: bone paired with bone (histology); marrow domains matched by reciprocal best correlation of held-out profiles centred **within marrow**; label programs retested in matched domains. Sections that are missing or unusable are skipped with the reason recorded, so the pipeline still passes | 09 |
| Regional capture failure (found in HD-04) | **Failed-capture blocks**: a block whose bins carry < 1/4 of the depth typical for their own tissue type (bone or marrow) is removed. Judging within tissue type keeps naturally shallow bone-rich blocks. HD-02: 0 bins removed; HD-01: 64; HD-04: 5,120 (lower part of the capture area) | 02, 09 |

Annotation is rule-based (Step 07, written before the result): a program is *supported* in a domain if padj < 0.05 and log2FC ≥ 0.58, **and still so after removing its highest-count gene** (so one abundant gene cannot carry a program); supported programs are ranked by the smaller of the full and leave-one-out fold change, and the label names two programs when they are within 0.5 log2 units.

**Current result (HD-02).** The selected resolution is 0.1 (reproducible fraction 0.88 vs 0.76 at 0.2). Three domains are reproducible and interpreted:

| Domain | Bins | Stability (median Jaccard) | Held-out markers (top) | Provisional label |
| --- | --- | --- | --- | --- |
| bone (H&E) | 6,391 | fixed by histology | 75 (*SOST*, *MEPE*, *DKK1*, *DMP1*, *PDPN*) | Osteocyte (robust log2FC 4.5) |
| marrow_0 | 4,193 | stable (0.86) | 10 (*ADIPOQ*, *PLIN4*, *FABP4*, *PLIN1*) | Adipocyte (1.7) |
| marrow_1 | 3,331 | stable (0.77) | 6 (*COMP*, *NID1*, *CD84*) | Cartilage / chondrocyte + Osteoclast (0.77 vs 0.72; mixed) |
| marrow_unstable | 485 | three domains with Jaccard 0.01–0.34 | not tested | Not interpreted |

Depth: domains explain 23% of log-depth variance within marrow; after removing the depth axis the two marrow domains are recovered with Jaccard 0.66 and 0.64 (noise level between splits: 0.86 and 0.77), so they are partly depth-linked but not depth artefacts. Step 08 shows that spatial smoothing is the choice that matters most (no smoothing: ARI 0.11 vs pipeline). Finer partitions (e.g. a plasma-cell domain at resolution 0.2, Jaccard 0.65–0.80) are listed in `04_domain_stability_all_resolutions.csv` but are not reported because the pre-set selection rule chose 0.1.

**Replication (Step 09).** HD-03 could not be used: its bin coordinates fall largely outside its H&E image and 69% of its bins have fewer than 10 UMI. HD-01 and HD-04 were processed (HD-04 after removing its failed-capture region).

| HD-02 domain | HD-01 | HD-04 |
| --- | --- | --- |
| bone → Osteocyte | replicated (log2FC 4.9) | replicated (log2FC 5.4) |
| marrow_0 → Adipocyte | not assessable (only one reproducible marrow domain) | not replicated (best reciprocal match r = 0.44) |
| marrow_1 → Cartilage + Osteoclast | not assessable | domain matched (r = 0.51) but neither program supported |

So the bone/osteocyte domain is the only result that holds across sections. The marrow partition is section-specific: HD-01's marrow has no reproducible substructure at this resolution, and HD-04's marrow is mostly one fatty domain plus a small osteoclast/myeloid domain (282 bins, osteoclast program log2FC 1.4) that has no counterpart in HD-02. The library IDs in the H5 files (`Human_HD_68_*` for HD-01/03, `Human_HD_82_*` for HD-02/04) suggest two donors with two sections each; this is inferred from the file names and should be checked against the GEO sample records before it is used.

`adata.X` remains log-normalized (all counts) for plots and program scores in Step 07.

`scripts/run_pipeline.py` reproduces the Revision 1 before/after comparison from the raw input files every time it runs (Section 7, Option A).

References: Lause, Berens & Kobak (2021), *Genome Biology* 22:258 (analytic Pearson residuals); Neufeld et al. (2024), *Biostatistics* 25(1):270–287 (count splitting); Hennig (2007), *Computational Statistics & Data Analysis* 52:258–271 (cluster-wise Jaccard stability); Ruifrok & Johnston (2001), *Analytical and Quantitative Cytology and Histology* 23:291–299 (colour deconvolution).


## 4. Download the project
Install [Git](https://git-scm.com/) and a Conda distribution such as [Miniforge](https://github.com/conda-forge/miniforge) if you do not already have them.

**Windows users**: We recommend using **Anaconda Prompt** to set up the Conda environment and run the analysis pipeline. On macOS, use a Conda-enabled terminal.

In a Conda-enabled terminal, run:

```bash
git clone https://github.com/LoganLHJ/VisiumHD_Tutorial.git
cd VisiumHD_Tutorial
```

If you downloaded the repository as a ZIP file instead, extract it and open a terminal in the extracted project folder. All commands below should be run from the project root (the directory containing `environment.yml`, `notebooks/`, and `scripts/`).

To check your location:

```bash
ls
```

You should see `environment.yml`, `notebooks`, and `scripts` (on Windows, use `dir` instead of `ls` if needed).


## 5. Prepare the input data
This tutorial uses the following files from [GEO GSM9936742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9936742):

```text
data/
├── GSM9936742_HD-02_filtered_feature_bc_matrix.h5
├── GSM9936742_HD-02_tissue_positions.parquet
└── GSM9936742_HD-02_tissue_hires_image.png
```

All three files are required: the tissue image defines the bone/marrow label (Step 02).

**Optional (Step 09, replication).** Place the same three files for HD-01 (GSM9936741), HD-03 (GSM9936743) and HD-04 (GSM9936744); GEO serves the parquet and PNG files gzipped (`.gz`), so decompress them first from [GSE342703](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE342703) in `data/`, named `GSM9936741_HD-01_filtered_feature_bc_matrix.h5` and so on. Missing sections are skipped and recorded in `results/tables/09_replication_sections.csv`.

Check whether these files are already included in your downloaded project. If any are missing, download them from the GEO record and place them in `data/` with exactly the filenames shown above. Do not rename or decompress the H5 file unless you also update the code.


## 6. Create the Conda environment
From the project root:

```bash
conda env create -f environment.yml
conda activate visiumHD
```

If an environment for this project already exists (for example one created from an earlier version of this repository, or under another name), update it to the current pinned versions instead of creating a new one:

```bash
conda env update -n <your-env-name> -f environment.yml
```

Register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name visiumHD --display-name "Python (visiumHD)"
```

The environment file should specify `name: visiumHD`. `numpy`, `scipy`, `scikit-learn`, `pynndescent` and `umap-learn` are pinned on purpose: newer `scikit-learn` / `pynndescent` releases return sparse arrays that `scanpy` 1.11.5 cannot read in `sc.pp.neighbors` (error: `'csr_array' object has no attribute 'getnnz'`). Dependency resolution can differ across platforms; successful installation and execution have only been verified on the tested macOS configuration.

The pipeline runner and the notebooks can run in different environments: the runner uses the Python you call it with, while the notebooks use the Jupyter kernel named by `--kernel`. Register the kernel from the same environment you run the pipeline in.


## 7. Run the analysis — choose one method
Both methods use the same nine notebooks and the same input data. You only need to choose one method, although you can use both.


### Option A — Run the entire pipeline automatically
Best for: Reproducing the complete workflow and generating outputs without opening notebooks individually.

From the project root, with the environment activated:

```bash
conda activate visiumHD
python scripts/run_pipeline.py --kernel visiumHD
```

The runner executes notebooks `01` through `09` in order, then runs the Revision 1 before/after comparison. A successful run ends with:

```text
PIPELINE PASS — all 9 selected notebooks executed
DIAGNOSTICS PASS — results/diagnostics/diagnostics.json
```

Review the execution log in `results/logs/` if a notebook fails. Correct the reported error before rerunning the pipeline. The diagnostics run only after all selected notebooks pass.

The diagnostics read the raw files in `data/` directly, do not depend on notebook outputs, and write `results/diagnostics/diagnostics.json`. They add about a minute. A full run takes about 7 minutes with HD-02 alone and about 9 minutes with HD-01/03/04 present; Step 04 (ten count splits) is the longest step. Optional flags:

```bash
python scripts/run_pipeline.py --kernel visiumHD --no-diagnostics   # notebooks only
python scripts/run_pipeline.py --diagnostics-only                    # comparison only, no notebooks
```


### Option B — Explore and execute notebooks in JupyterLab
Best for: Learning how the analysis works, checking intermediate results, and modifying code or parameters one cell at a time.

From the project root, with the environment activated:

```bash
conda activate visiumHD
jupyter lab
```

If `jupyter lab` is not available, install JupyterLab in the active environment:

```bash
conda install -c conda-forge jupyterlab
```

JupyterLab usually opens automatically in your browser. Otherwise, copy the local URL shown in the terminal (often starting with `http://localhost:8888/lab`) and open it in your browser. The analysis runs on your computer, not on a remote cloud service.

In JupyterLab:

1. Open the `notebooks/` directory.
2. Open `01_data_loading.ipynb`.
3. Select the Python (visiumHD) kernel in the notebook's kernel selector.
4. Run each cell in order using Shift + Enter, and inspect its outputs.
5. Continue with notebooks `02` through `09` in numerical order.

If you change analysis parameters, downstream notebooks may need to be rerun. Some notebooks read intermediate results saved by previous notebooks, so do not skip earlier steps on a fresh project.

To stop JupyterLab, return to the terminal where it is running and press Ctrl + C.


## 8. Where to find results
Generated files are stored under `results/`:

| Directory | Contents |
| --- | --- |
| `results/adata/` | Processed AnnData objects, and `04_split_embeddings.npz` (PCA of the 10 count splits, reused by Step 08) |
| `results/figures/` | Analysis plots and spatial visualizations |
| `results/tables/` | QC summaries, marker tables, and other tabular outputs |
| `results/executed_notebooks/` | Notebooks saved with outputs from automated execution |
| `results/logs/` | Pipeline execution logs |
| `results/diagnostics/` | Before/after method comparison (written on every run unless `--no-diagnostics`) |

The `results/` directory is ignored by Git. Rerunning analyses may overwrite existing results, so make a backup if you need to preserve a particular run.


## 9. Interpretation and limitations
- Spatial bins are not individual cells. A 56-µm bin may contain multiple cells or cell types; labels name the dominant program of a domain, not a cell type.
- Replication is limited: of the three other sections, HD-03 is unusable (coordinates not aligned with its image, very low counts) and HD-04 lost about a third of its capture area to failed capture. Only the bone/osteocyte domain replicated (HD-01 and HD-04); the marrow domains did not. Marrow results should be treated as specific to HD-02.
- Tissue was FFPE and EDTA-decalcified (GEO series design); decalcification degrades RNA in mineralised matrix, which contributes to the low depth of bone bins.
- The bone/marrow label comes from colour segmentation of one H&E image. Eosinophilic non-bone objects larger than about 200 pixels (e.g. haemorrhage, dense collagen) would be counted as bone; 1,560 bins straddle a trabecular edge (`boundary_bin`). Image registration is supported by a grid fit and the agreement with depth, not by a registration file.
- Only coarse marrow domains are reproducible. The resolution rule favours coverage by reproducible domains; finer domains that are partly reproducible at higher resolution are listed but not interpreted.
- Leiden seed alone changes marrow labels (ARI 0.56 across seeds 0/1/2 on one split), about as much as count-splitting noise; per-domain Jaccard is the safer summary than any single labelling.
- The two marrow domains are partly linked to depth (Jaccard 0.64–0.66 after removing the depth axis). Marrow cellularity changes RNA content, so this is expected, but boundaries should be read as approximate.
- Count splitting assumes Poisson-like counts. With overdispersed counts the halves are not fully independent, so held-out tests reduce but do not remove double dipping.
- Block-level p-values are approximate: blocks (448 µm) are less dependent than bins but not independent, and the null calibration shows slight excess at small domain sizes (up to 8% at p < 0.05). Use p-values to screen and fold changes to rank.
- Program labels depend on the curated gene lists. *COMP* and *COL11A1* (the main contributors to the "cartilage" program in marrow_1) are also expressed in fibrous and tendon-like tissue; the label is a hypothesis for histological review.
- Genes such as *ZNF549*/*ZNF550* are enriched in bone bins without an obvious osteocyte role; they may reflect probe background in low-RNA tissue.
- The number of principal components (30) is a default; 10 PCs give ARI 0.74 with the pipeline labels (Step 08).
- No Tangram or reference-based mapping is included.

This tutorial is intended for education and exploratory analysis, not clinical or diagnostic use.


## 10. Troubleshooting
`cd: no such file or directory` — Check where you cloned or extracted the repository. Use the actual folder name and path; do not assume it is located on your Desktop.

`conda: command not found` — Install a Conda distribution and reopen a Conda-enabled terminal.

`No such file or directory` for a GEO input file — Check that all required files are present under `data/` and that filenames match exactly.

Jupyter kernel `visiumHD` is missing — Activate the environment and rerun the `ipykernel install` command in Section 6.

`Papermill is not installed in this Python environment` — The active environment is not the one built from `environment.yml`. Run `conda env update -n <your-env-name> -f environment.yml` in it, or activate `visiumHD`.

`'csr_array' object has no attribute 'getnnz'` in Step 04 — `scikit-learn` or `pynndescent` is newer than the pinned versions. Run `conda env update -f environment.yml` to restore them.

`ModuleNotFoundError: No module named 'skimage'` in Step 02 — The environment predates Revision 2. Run `conda env update -n <your-env-name> -f environment.yml`.

`AssertionError: Bone fraction does not track low depth` or `Histology and depth labels disagree` in Step 02 — The segmentation did not find bone matrix in the image (for another dataset: check that the image is H&E and that coordinates are in the same pixel space as the image).

`AssertionError: Non-finite Pearson residuals` in Step 03 — You are running an older copy of `03_normalization.ipynb`. Pull the latest version of the repository.

`jupyter: command not found` — Activate `visiumHD` and install JupyterLab as described in Option B.

A later notebook fails when run by itself — Run earlier notebooks in order to generate the intermediate files it expects.

---

Dataset: [GEO GSM9936742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9936742)  
Repository: [LoganLHJ/VisiumHD_Tutorial](https://github.com/LoganLHJ/VisiumHD_Tutorial)
