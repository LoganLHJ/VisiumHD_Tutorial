# Visium HD Spatial Transcriptomics Tutorial

A reproducible Scanpy/Squidpy workflow for human subchondral bone (Visium HD, 56-µm bins), using GEO series [GSE342703](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE342703). The main analysis uses section HD-02 ([GSM9936742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9936742)); HD-01, HD-03 and HD-04 are used to test replication.

> Exploratory, bin-level analysis of tissue domains. It does not identify single cells. Not for clinical use.

**Tested on** macOS (Apple Silicon) and Linux.

## Quick start

```bash
git clone https://github.com/LoganLHJ/VisiumHD_Tutorial.git
cd VisiumHD_Tutorial
conda env create -f environment.yml        # existing env: conda env update -n visiumHD -f environment.yml
conda activate visiumHD
python -m ipykernel install --user --name visiumHD --display-name "Python (visiumHD)"
python scripts/run_pipeline.py --kernel visiumHD
```

A successful run (about 5–9 minutes) ends with:

```text
PIPELINE PASS — all 9 selected notebooks executed
DIAGNOSTICS PASS — results/diagnostics/diagnostics.json
```

To work step by step instead, run `jupyter lab` and execute `notebooks/01` to `09` in order with the *Python (visiumHD)* kernel.

## Input data

Put the files in `data/` with these exact names. The HD-02 files are required. The other sections are optional, and Step 09 skips any that are missing.

```text
data/GSM9936742_HD-02_filtered_feature_bc_matrix.h5
data/GSM9936742_HD-02_tissue_positions.parquet
data/GSM9936742_HD-02_tissue_hires_image.png
data/GSM9936741_HD-01_...   GSM9936743_HD-03_...   GSM9936744_HD-04_...   (same three suffixes)
```

GEO serves the `.parquet` and `.png` files gzipped, so decompress them first. Leave the `.h5` files as they are.

## Workflow

| Step | What it does |
| --- | --- |
| 01 | Load counts and spatial coordinates |
| 02 | QC; label each bin **bone or marrow from the H&E image**; remove failed-capture blocks |
| 03 | Split counts into training and test halves; Pearson-residual PCA of the training half |
| 04 | Cluster marrow into domains; measure each domain's stability across 10 count splits; depth diagnostics |
| 05 | Neighbourhood enrichment; Moran's I |
| 06 | Domain markers on the held-out half (spatial-block pseudobulk test, with null calibration) |
| 07 | Test gene programs per domain; give rule-based provisional labels |
| 08 | Sensitivity to smoothing, PCs, depth and Leiden seed |
| 09 | Rerun the identical pipeline on HD-01/03/04 and test replication |

Shared code is in `src/visium_methods.py` and `src/section_pipeline.py`. Outputs go to `results/` (figures, tables, executed notebooks, logs), which Git ignores.

## Key method choices

| Problem | Choice |
| --- | --- |
| Low depth is biology here: mineralized bone holds little RNA | Do not filter low-UMI bins. Take the bone label from the image, not from depth |
| Log-normalizing very shallow bins makes PC1 track depth | Analytic Pearson residuals (Lause et al. 2021) |
| Testing markers on the counts that defined the clusters (double dipping) | Count splitting: cluster on one half, test on the other (Neufeld et al. 2024) |
| Bins are shallow and spatially dependent | Aggregate bins into 448-µm blocks; compare each domain with its surroundings in the same block; use a cluster-robust score test |
| One clustering run can be noise | Keep only domains with median Jaccard ≥ 0.5 across 10 splits (Hennig 2007) |
| One abundant gene can carry a whole program | A program must still be supported after removing its top gene |

## Results

**HD-02.** There are three reproducible domains.

| Domain | Bins | Top held-out markers | Provisional label |
| --- | --- | --- | --- |
| bone (H&E) | 6,391 | *SOST*, *MEPE*, *DKK1*, *DMP1* | Osteocyte |
| marrow_0 | 4,193 | *ADIPOQ*, *FABP4*, *PLIN1* | Adipocyte |
| marrow_1 | 3,331 | *COMP*, *NID1*, *CD84* | Cartilage + Osteoclast (mixed) |

**Replication.**

| HD-02 domain | HD-01 | HD-04 |
| --- | --- | --- |
| bone → Osteocyte | replicated | replicated |
| marrow_0 / marrow_1 | not assessable | not replicated |

HD-03 was skipped because its coordinates do not align with its image. HD-04 was analysed after removing a failed-capture region.

**Conclusion:** the osteocyte-rich bone domain holds across sections. The marrow domains are specific to HD-02.

## Limitations

- A 56-µm bin contains several cells. Labels describe a domain's dominant program, not a cell type.
- The bone label comes from colour segmentation of a single H&E image. Image registration is checked indirectly (grid fit and agreement with depth).
- Block-level p-values are approximate. Use them to screen and use fold changes to rank.
- The tissue was EDTA-decalcified FFPE, which lowers RNA in bone.
- Library IDs suggest two donors (HD-01/03 and HD-02/04). This is not verified.

## Troubleshooting

| Message | Fix |
| --- | --- |
| `Papermill is not installed` | You are in the wrong environment: run `conda activate visiumHD` |
| `No module named 'skimage'` | Run `conda env update -n visiumHD -f environment.yml` |
| `'csr_array' object has no attribute 'getnnz'` | Packages are newer than pinned: update the environment as above |
| `No such file or directory` (input) | Check the file names in `data/` |
| A later notebook fails on its own | Run the earlier notebooks first |

References: Lause et al. 2021 *Genome Biol* 22:258 · Neufeld et al. 2024 *Biostatistics* 25:270 · Hennig 2007 *Comput Stat Data Anal* 52:258 · Ruifrok & Johnston 2001 *Anal Quant Cytol Histol* 23:291
