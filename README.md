# Visium HD Spatial Transcriptomics Tutorial

[![CI](https://github.com/LoganLHJ/VisiumHD_Tutorial/actions/workflows/ci.yml/badge.svg)](https://github.com/LoganLHJ/VisiumHD_Tutorial/actions/workflows/ci.yml)

A reproducible Scanpy/Squidpy workflow for human subchondral bone (Visium HD, 56-µm bins), using GEO series [GSE342703](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE342703). The main analysis uses section HD-02 ([GSM9936742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9936742)); HD-01, HD-03 and HD-04 are used to test replication.

> Exploratory, bin-level analysis of tissue domains. It does not identify single cells. Not for clinical use.

**Tested on** macOS (Apple Silicon) and Linux, Python 3.11. CI runs the unit tests and the full pipeline on HD-02 on every push.

## Quick start

```bash
git clone https://github.com/LoganLHJ/VisiumHD_Tutorial.git
cd VisiumHD_Tutorial
conda env create -f environment.yml        # existing env: conda env update -n visiumHD -f environment.yml
conda activate visiumHD
python -m ipykernel install --user --name visiumHD --display-name "Python (visiumHD)"
python scripts/run_pipeline.py --kernel visiumHD
```

A successful run (about 10–15 minutes) ends with:

```text
PIPELINE PASS — all 10 selected notebooks executed
DIAGNOSTICS PASS — results/diagnostics/diagnostics.json
```

To work step by step instead, run `jupyter lab` and execute `notebooks/01` to `10` in order with the *Python (visiumHD)* kernel. Without conda: `pip install -r requirements.txt` in Python 3.11.

## Input data

Put the files in `data/` with these exact names. The HD-02 files are required (and included). Everything else is optional; a step that needs a missing file records why it skipped and the pipeline still passes.

| File(s) | Used by | Where to get it |
| --- | --- | --- |
| `GSM9936742_HD-02_filtered_feature_bc_matrix.h5`, `_tissue_positions.parquet`, `_tissue_hires_image.png` | all steps | GEO GSM9936742 (in the repo) |
| The same three files for `GSM9936741_HD-01`, `GSM9936743_HD-03`, `GSM9936744_HD-04` | Step 09 (replication) | GEO sample pages |
| `GSM9936742_HD-02_scalefactors_json.json(.gz)` | Step 02 (registration check) | GEO GSM9936742 |
| `annotations/HD-02_bone_annotation.csv` | Step 02 (segmentation accuracy) | your labels, made with `scripts/make_annotation_tool.py` |
| `reference/<name>.h5ad` (scRNA-seq, raw counts, `obs['cell_type']`) | Step 10 (reference-based deconvolution) | e.g. a bone marrow / bone atlas |

GEO serves the `.parquet`, `.png` and `.json` files gzipped: decompress the first two; the JSON may stay `.gz`. Leave `.h5` files as they are.

## Workflow

| Step | What it does |
| --- | --- |
| 01 | Load counts and spatial coordinates |
| 02 | QC; label each bin **bone or marrow from the H&E image**; remove failed-capture blocks; validate the segmentation (manual labels) and registration (`scalefactors_json`) when available |
| 03 | Split counts into training and test halves; Pearson-residual PCA of the training half |
| 04 | Cluster marrow into domains; measure each domain's stability across 10 count splits; depth diagnostics |
| 05 | Neighbourhood enrichment; Moran's I |
| 06 | Domain markers on the held-out half (spatial-block pseudobulk test, with null calibration) |
| 07 | Test gene programs per domain; give rule-based provisional labels |
| 08 | Sensitivity: smoothing, PCs, depth, Leiden seed, **NB data thinning, block size, BANKSY-style features, consensus clustering** |
| 09 | Rerun the identical pipeline on HD-01/03/04 and test replication |
| 10 | **Deconvolution**: reference-free topic model (K chosen on held-out counts); reference-based NNLS when a reference is supplied |

Shared code is in `src/` (`visium_methods.py`, `section_pipeline.py`, `deconvolution.py`) and is unit-tested in `tests/`. Outputs go to `results/`, which Git ignores.

**Editing notebooks.** Each notebook is paired with a plain-text source in `notebooks/source/` (jupytext, see `jupytext.toml`). Edit either side, then run `jupytext --sync notebooks/*.ipynb`; CI fails if a pair is out of sync. Run `pytest -q tests` before pushing.

## Key method choices

| Problem | Choice |
| --- | --- |
| Low depth is biology here: mineralized bone holds little RNA | Do not filter low-UMI bins. Take the bone label from the image, not from depth |
| Log-normalizing very shallow bins makes PC1 track depth | Analytic Pearson residuals (Lause et al. 2021) |
| Testing markers on the counts that defined the clusters (double dipping) | Count splitting: cluster on one half, test on the other (Neufeld et al. 2024); NB data thinning as a sensitivity check |
| Bins are shallow and spatially dependent | Aggregate bins into 448-µm blocks; compare each domain with its surroundings in the same block; cluster-robust score test |
| A marrow domain compared with "everything else" includes bone | Bone is compared with marrow; **a marrow domain only with the other marrow** |
| One clustering run can be noise | Keep only domains with median Jaccard ≥ 0.5 across 10 splits (Hennig 2007) |
| One abundant gene can carry a whole program | A program must still be supported after removing its top gene |
| A bin mixes several cells | Topic-model deconvolution; number of topics chosen by held-out likelihood |

## Results (HD-02)

**Domains.** Three domains are reproducible across 10 count splits (bone is fixed by histology).

| Domain | Bins | Stability (median Jaccard) | Held-out gene markers | Provisional label (program log2FC) |
| --- | --- | --- | --- | --- |
| bone (H&E) | 6,391 | fixed | 75 (*SOST*, *MEPE*, *DKK1*, *DMP1*, *PDPN*) | Osteocyte (4.5) |
| marrow_0 | 4,193 | 0.86 | none at 2-fold | Adipocyte (1.7) |
| marrow_1 | 3,331 | 0.77 | none at 2-fold | Osteoclast + Cartilage, mixed (1.2) |

Against the other marrow only, no single gene reaches the 2-fold marker rule in the marrow domains; the labels rest on program-level tests.

**Robustness (Step 08).**

| Check | Result |
| --- | --- |
| NB data thinning instead of Poisson | Domains similar (ARI 0.68); Osteocyte, Adipocyte and Cartilage still supported; **Osteoclast not** (padj 0.14) |
| Block size 224–896 µm | All labels supported at every size; null calibration 4.3–4.9% at p < 0.05 |
| BANKSY-style features | Same broad domains (Jaccard 0.70 / 0.63) |
| Consensus clustering (30 runs) | Same domains (Jaccard 0.89 / 0.82; certainty 0.85 / 0.82) |

**Deconvolution (Step 10).** Held-out likelihood chooses K = 4 topics (K = 4–8 within 0.01 per count): cartilage-matrix/remodelling (*COMP*, *CTSK*), osteoblast/bone matrix (*COL1A1*, *BGLAP*), adipocyte (with plasma-cell IG genes) and osteocyte (*SOST*, *MEPE*, *DMP1*). The osteocyte topic tracks the H&E bone fraction (r = 0.62) but is the least reproducible between seeds (r = 0.69). Bone bins are mixtures (osteocyte topic 0.36 on average).

**Replication (Step 09).** HD-03 is skipped (coordinates not aligned with its image); HD-04 is analysed after removing a failed-capture region.

| HD-02 domain | HD-01 | HD-04 |
| --- | --- | --- |
| bone → Osteocyte | replicated (log2FC 4.9) | replicated (log2FC 5.4) |
| marrow_0 → Adipocyte | not assessable (one reproducible marrow domain) | not replicated (best reciprocal match r = 0.49) |
| marrow_1 → Osteoclast + Cartilage | not assessable | not replicated (r = 0.44) |

**Conclusion:** the osteocyte-rich bone domain holds across sections, splitting models and methods. The marrow domains are robust within HD-02 but specific to it, and the osteoclast part of marrow_1 depends on the count-splitting model.

## Diagnostics

`scripts/run_pipeline.py` ends by checking, on the raw files and independently of the notebooks, the assumptions the methods rely on (`results/diagnostics/diagnostics.json`): grid registration, histology label vs depth, depth removed by normalization, null calibration of the marker test (required), and overdispersion of the counts (advisory: it currently warns that the Poisson assumption of count splitting is violated, see Step 08).

## Limitations

- A 56-µm bin contains several cells. Labels describe a domain's dominant program, not a cell type. Only 56-µm bins are public, so 8-µm or cell-level analysis is not possible.
- The bone label comes from colour segmentation of one H&E image. Its accuracy is reported only once manual labels are supplied.
- Counts are strongly overdispersed (median NB size ≈ 0.2), so Poisson count splitting leaves some dependence between halves. The NB-thinning check shows which conclusions depend on it.
- Block-level p-values are approximate. Use them to screen and use fold changes to rank.
- The tissue was EDTA-decalcified FFPE, which lowers RNA in bone.
- Library IDs suggest two donors (HD-01/03 and HD-02/04). This is not verified.

## Troubleshooting

| Message | Fix |
| --- | --- |
| `Papermill is not installed` | You are in the wrong environment: run `conda activate visiumHD` |
| `No module named 'skimage'` or `'jupytext'` | Run `conda env update -n visiumHD -f environment.yml` |
| `'csr_array' object has no attribute 'getnnz'` | Packages are newer than pinned: update the environment as above |
| `No such file or directory` (input) | Check the file names in `data/` |
| `OUT OF SYNC` in CI | Run `jupytext --sync notebooks/*.ipynb` and commit both files |
| A later notebook fails on its own | Run the earlier notebooks first |

References: Lause et al. 2021 *Genome Biol* 22:258 · Neufeld et al. 2024 *Biostatistics* 25:270 · Neufeld, Dharamshi, Gao & Witten 2024 *JMLR* 25:57 (data thinning) · Hennig 2007 *Comput Stat Data Anal* 52:258 · Monti et al. 2003 *Mach Learn* 52:91 · Singhal et al. 2024 *Nat Genet* 56:431 (BANKSY) · Miller et al. 2022 *Nat Commun* 13:2339 (STdeconvolve) · Ruifrok & Johnston 2001 *Anal Quant Cytol Histol* 23:291
