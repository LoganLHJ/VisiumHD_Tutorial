# Visium HD Spatial Transcriptomics Tutorial
An exploratory, reproducible Scanpy/Squidpy workflow for the public GEO dataset [GSM9936742 (HD-02)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9936742), analyzed using 56-µm spatial bins.

This tutorial is intended for researchers getting started with Visium HD spatial transcriptomics. You can run all eight notebooks automatically or explore them interactively in JupyterLab.

**Tested platforms**: macOS (Apple Silicon) and Windows, using Python 3.11 and a Conda environment. The current pipeline (with the method revisions in Section 3) has been executed end to end on macOS (Apple Silicon). Windows was verified with the earlier version of the pipeline and has not been re-tested since the revisions. Linux has not been tested.

> Scope: This is an exploratory bin-level workflow, not single-cell identification. The original GitHub workflow does not perform Tangram mapping or reference-based cell-type deconvolution.


## 1. Dataset and research question
**Source.** HD-02 (GSM9936742) is one of four Visium HD sections (HD-01 to HD-04, GSM9936741–GSM9936744) in GEO series [GSE342703](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE342703), *Spatial transcriptomics reveals microenvironmental heterogeneity in osteoarthritic subchondral bone* (Homo sapiens; platform GPL30173; BioProject PRJNA1508755; submitted 9 August 2026). This repository analyses HD-02 only. The tissue is recorded here as human femoral head. Donor, disease status and sampling region for HD-02 are given in the GEO sample record; check them there before drawing any disease-related conclusion, because this repository does not use or verify them.

**Processing by the data submitters** (read from the H5 file attributes): Space Ranger 3.1.2, Visium HD v1 chemistry, GRCh38 probe-based gene expression, library `Human_HD_82_batch2`. The 56 × 56 µm bins are a custom bin size produced by Space Ranger's `--custom-bin-size` option (barcodes are named `s_056um_<row>_<col>-1`); Space Ranger's default outputs are 2, 8 and 16 µm. The 120 × 120 bins (6.72 mm) cover the whole capture area, and every bin is flagged as under tissue. This repository did not re-bin the data and cannot reproduce the 56-µm binning without the raw Space Ranger outputs.

**Why 56 µm.** The bin size was chosen by the submitters, not here. At 56 µm the bins are shallow (median 139 UMIs) and mix several cells, so the analysis targets tissue domains, not cell types.

**Research question.** *In a single section of human subchondral bone, which tissue domains are reproducible at 56-µm resolution, and which transcriptional programs distinguish the mineralized-bone compartment, bone-surface regions and marrow?* With one section, answers are descriptive; replication would use HD-01, HD-03 and HD-04 from the same series.


## 2. Workflow overview
| Notebook | Purpose |
| --- | --- |
| `01_data_loading.ipynb` | Load expression data and spatial coordinates |
| `02_quality_control.ipynb` | Inspect quality-control metrics, label bone vs marrow compartments and check the label against the H&E image |
| `03_normalization.ipynb` | Log-normalize, split counts into train/test halves, and compute a Pearson-residual PCA |
| `04_clustering.ipynb` | Build spatial domains: bone as one domain, marrow clustered at a reproducibility-selected resolution |
| `05_spatial_analysis.ipynb` | Examine spatial patterns on a square-grid neighbour graph |
| `06_marker_analysis.ipynb` | Identify candidate cluster marker genes on held-out counts |
| `07_biological_annotation.ipynb` | Explore marker-based biological annotations |
| `08_robustness_checks.ipynb` | Check robustness, including clustering stability across independent count splits |

Run notebooks in numerical order. Later steps may depend on files produced by earlier ones. Methods shared by Steps 03, 04 and 08 are in `src/visium_methods.py`, so the reported clustering and its stability checks run the same code.


## 3. Method revisions and why they were made
Running a sparsity / row-scale check on HD-02 showed that the original workflow was driven by sequencing depth: the matrix is 99.1% zeros, UMI totals per bin vary with a coefficient of variation of 1.30 (median 139 UMIs), and PC1 of the log-normalized data correlated with log depth at r = 0.75.

Overlaying the bins on the H&E image showed why. Bins with fewer than 50 UMIs sit on mineralized trabecular bone, which holds few cells, while marrow bins carry about ten times more RNA. Depth is strongly spatially structured (Moran's I of log depth = 0.78 on the bin grid). Step 02 checks this independently: a bone/marrow label made from image brightness alone (Otsu threshold) agrees with the depth-based label for 87.5% of bins (Cohen's κ = 0.75), and saves the overlay as `results/figures/02_compartment_vs_histology.png`. Low depth in this dataset is therefore mostly a tissue compartment, not only technical noise, so neither filtering low-UMI bins (which would delete bone) nor regressing out depth (which would erase biology) is appropriate.

| Step | Original | Revised | Reason |
| --- | --- | --- | --- |
| 02 | No compartment information | `obs['compartment']`: bone vs marrow from a 2-component Gaussian mixture on log10 UMI; no bins removed | Keep low-depth bone bins and analyse depth as tissue |
| 03–04 | `normalize_total` (10,000) + `log1p`, PCA on Seurat HVGs | Analytic Pearson residuals (theta = 100) on residual-variance HVGs; PCA stored in `obsm['X_pca_pr']` | Rescaling a median of 139 UMIs to 10,000 made PC1 track depth (r = 0.75 → 0.04 after the change) |
| 03, 06 | Markers tested on the same counts used to build the clusters | Count splitting: each count is split into `counts_train` (clustering) and `counts_test` (marker tests) by binomial thinning, p = 0.5 | Avoid double dipping; testing on the clustering counts inflates the number of clusters that appear to have markers |
| 06 | Markers ranked by test statistic | Ranked by log fold change; must be detected in ≥ 10% of the cluster's bins; `pct_difference` exported | Bins are spatially dependent, so p-values stay optimistic and serve only as a screening filter |
| 05 | Generic 6-nearest-neighbour graph on pixel coordinates | 4-neighbour square-grid graph from `array_row` / `array_col` | On a square grid the 4 diagonal neighbours tie in distance, so kNN-6 picks 2 of them arbitrarily |
| 03–04 | Leiden at resolution 0.5 on all bins (about 30 clusters) | Compartments recomputed from `counts_train` (`obs['compartment_train']`); bone kept as one domain; marrow clustered on a PCA averaged over 2 rings of grid neighbours, exact kNN graph; resolution chosen from 0.1–0.5 by agreement across three count splits (seeds 42, 7, 123) | The original clusters did not reproduce: rebuilt on independent count splits they agreed with ARI ≈ 0.26. Bone subclusters barely reproduce (ARI about 0.15), so bone is not subdivided |
| 08 | Leiden resolution changed on one fixed graph | Domains rebuilt on three count splits; agreement reported for the pipeline, marrow bins only, no smoothing, 10 PCs, bone subclustered and Leiden seed | Measures reproducibility against sampling noise, not only parameter sensitivity |

**Current result.** The resolution sweep selects 0.1, which gives six domains: bone plus five marrow domains. Across count splits these agree with ARI 0.75 over all bins and 0.57 over marrow bins only (Leiden seed alone: 0.91). Held-out markers point to bone-surface matrix and osteoclast activity (*COL1A1*, *SPARC*, *COMP*, *CTSK*), osteoblastic matrix (*BGLAP*, *COL1A1*), adipocytic marrow (*FABP4*, *PLIN1*) and plasma cells (*IGKC*, *IGHG1*). Finer partitions were not reproducible in this section.

`adata.X` remains log-normalized (all counts) for plots and program scores in Step 07.

`scripts/run_pipeline.py` reproduces this before/after comparison from the raw input files every time it runs (Section 7, Option A).

References: Lause, Berens & Kobak (2021), *Genome Biology* 22:258 (analytic Pearson residuals); Neufeld et al. (2024), *Biostatistics* 25(1):270–287 (count splitting).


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

The H5 expression matrix and parquet spatial coordinates are required. The high-resolution tissue image is provided as a reference.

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
Both methods use the same eight notebooks and the same input data. You only need to choose one method, although you can use both.


### Option A — Run the entire pipeline automatically
Best for: Reproducing the complete workflow and generating outputs without opening notebooks individually.

From the project root, with the environment activated:

```bash
conda activate visiumHD
python scripts/run_pipeline.py --kernel visiumHD
```

The runner executes notebooks `01` through `08` in order, then runs the before/after method comparison from Section 3. A successful run ends with:

```text
PIPELINE PASS — all 8 selected notebooks executed
DIAGNOSTICS PASS — results/diagnostics/diagnostics.json
```

Review the execution log in `results/logs/` if a notebook fails. Correct the reported error before rerunning the pipeline. The diagnostics run only after all selected notebooks pass.

The diagnostics read the raw files in `data/` directly, do not depend on notebook outputs, and write `results/diagnostics/diagnostics.json`. They add well under a minute on the tested Mac. Optional flags:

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
5. Continue with notebooks `02` through `08` in numerical order.

If you change analysis parameters, downstream notebooks may need to be rerun. Some notebooks read intermediate results saved by previous notebooks, so do not skip earlier steps on a fresh project.

To stop JupyterLab, return to the terminal where it is running and press Ctrl + C.


## 8. Where to find results
Generated files are stored under `results/`:

| Directory | Contents |
| --- | --- |
| `results/adata/` | Processed AnnData objects and intermediate analysis data |
| `results/figures/` | Analysis plots and spatial visualizations |
| `results/tables/` | QC summaries, marker tables, and other tabular outputs |
| `results/executed_notebooks/` | Notebooks saved with outputs from automated execution |
| `results/logs/` | Pipeline execution logs |
| `results/diagnostics/` | Before/after method comparison (written on every run unless `--no-diagnostics`) |

The `results/` directory is ignored by Git. Rerunning analyses may overwrite existing results, so make a backup if you need to preserve a particular run.


## 9. Interpretation and limitations
- Spatial bins are not individual cells. A 56-µm bin may contain multiple cells or cell types.
- QC filtering is intentionally not applied. Low-UMI bins largely correspond to trabecular bone, so they are labelled as a compartment rather than removed. The label comes from UMI depth; it agrees with an image-only label at κ = 0.75, which is substantial but not perfect agreement, so a minority of bins are likely mislabelled.
- "Marrow" here means the high-RNA compartment. It includes bone-surface regions (osteoblast- and osteoclast-rich) as well as marrow proper.
- Single tissue section. With one sample, results are descriptive and cannot be generalised across donors or conditions. The other three sections in GSE342703 are the natural replication set.
- Only coarse domains are reproducible. Marrow domains agree across count splits with ARI 0.57 at the selected resolution, and four of the six domains have at least one marker on held-out counts. Treat domain boundaries as approximate.
- Split-half agreement is a conservative estimate: each split has half the counts, so full-data domains are expected to be somewhat more stable than reported.
- The resolution is chosen from four candidates by maximum agreement, which slightly favours the chosen value; with three splits the agreement estimates are themselves noisy.
- The number of principal components (30) is a default, not data-driven. The variance elbow is near PC 8; using 10 PCs gives similar agreement (Step 08).
- About 1% of bins (`obs['no_residual_pca']`) have no counts in the selected genes after count splitting. Their Pearson residuals are undefined, so they get a zero PCA row before spatial smoothing, which then fills them from their neighbours.
- Count splitting assumes Poisson-like counts. With overdispersed counts the two halves are not fully independent, so held-out marker tests reduce but do not remove double dipping.
- Spatial dependence affects statistical interpretation. Nearby bins are not independent, so marker p-values remain optimistic even on held-out counts. Interpret effect sizes, not p-values.
- Histology-image registration has not been formally validated. The bin coordinates fall inside the supplied H&E image at a scale of 1, and the image-based and depth-based compartment labels agree (κ = 0.75), which supports the alignment, but no registration transform is checked.
- Most clusters remain biologically unresolved. Marker-based labels are exploratory hypotheses, not validated cell identities.
- No Tangram or reference-based mapping is included. This repository intentionally retains the original eight-notebook Scanpy/Squidpy workflow.

This tutorial is intended for education and exploratory analysis, not clinical or diagnostic use.


## 10. Troubleshooting
`cd: no such file or directory` — Check where you cloned or extracted the repository. Use the actual folder name and path; do not assume it is located on your Desktop.

`conda: command not found` — Install a Conda distribution and reopen a Conda-enabled terminal.

`No such file or directory` for a GEO input file — Check that all required files are present under `data/` and that filenames match exactly.

Jupyter kernel `visiumHD` is missing — Activate the environment and rerun the `ipykernel install` command in Section 6.

`Papermill is not installed in this Python environment` — The active environment is not the one built from `environment.yml`. Run `conda env update -n <your-env-name> -f environment.yml` in it, or activate `visiumHD`.

`'csr_array' object has no attribute 'getnnz'` in Step 04 — `scikit-learn` or `pynndescent` is newer than the pinned versions. Run `conda env update -f environment.yml` to restore them.

`AssertionError: Non-finite Pearson residuals` in Step 03 — You are running an older copy of `03_normalization.ipynb`. Pull the latest version of the repository.

`jupyter: command not found` — Activate `visiumHD` and install JupyterLab as described in Option B.

A later notebook fails when run by itself — Run earlier notebooks in order to generate the intermediate files it expects.

---

Dataset: [GEO GSM9936742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9936742)  
Repository: [LoganLHJ/VisiumHD_Tutorial](https://github.com/LoganLHJ/VisiumHD_Tutorial)
