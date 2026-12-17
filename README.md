# Visium Tutorial: A Case Study of Subchondral Bone at 56 µm

*A case study in statistically careful analysis of Visium-level (spot-scale) data*

A reproducible Scanpy/Squidpy workflow for human subchondral bone, using 56-µm square bins from GEO series [GSE342703](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE342703). The main analysis uses section HD-02 ([GSM9936742](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9936742)); HD-01, HD-03 and HD-04 are used to test replication.

**Why "Visium" and not "Visium HD".** The data were generated on the 10x Genomics Visium HD platform, but only the submitters' 56-µm bins are public. At that size a bin is close to a standard Visium spot (55 µm) and holds several cells, so the analysis is a spot-level, Visium-style analysis rather than the high-resolution (2/8 µm) workflow Visium HD is built for.

> Exploratory, bin-level analysis of tissue domains. It does not identify single cells. Not for clinical use.

## Who this is for

**Level: intermediate.** You know Python and the basics of Scanpy (normalization, PCA, clustering) and want to learn how to analyse spatial bins that are **shallow and whose depth follows the tissue**, without fooling yourself. The case is human osteoarthritic subchondral bone, where mineralized bone holds little RNA, so depth is biology, not noise.

What you will learn, step by step:

- why low depth here is a tissue compartment, and how to define compartments from the H&E image instead of from depth;
- how to keep normalization from tracking depth (Pearson residuals) and check that it worked;
- how to avoid double dipping (count splitting; NB data thinning) and test markers on held-out counts;
- how to test spatially dependent bins (block pseudobulk, cluster-robust test) and **calibrate the test under a null**;
- how to report only domains that reproduce (count splits, Jaccard, consensus, other methods);
- how to deconvolve mixed bins with a topic model whose size is chosen on held-out data;
- how to check whether a result replicates in other sections.

**Not covered.** This is not a general Visium or Visium HD walkthrough. Only the submitters' 56-µm bins are public for this dataset, so the repository does not show the standard Space Ranger `binned_outputs` (2/8/16 µm), choosing a bin size, nucleus or cell segmentation, or SpatialData. For those, start from the [Space Ranger documentation](https://www.10xgenomics.com/support/software/space-ranger), the [scverse SpatialData](https://spatialdata.scverse.org) and [Squidpy](https://squidpy.readthedocs.io) tutorials, and [bin2cell](https://github.com/Teichlab/bin2cell) for cell-level Visium HD. Several steps are specific to bone (H&E bone segmentation, bone/marrow contrasts); the reasoning transfers, the code needs adapting (see *Limitations → Applying this to standard Visium data*).

**Tested on** macOS (Apple Silicon) and Linux, Python 3.11.

## Quick start

```bash
git clone https://github.com/LoganLHJ/Visium_Tutorial.git
cd Visium_Tutorial
conda env create -f environment.yml        # existing env: conda env update -n visium -f environment.yml
conda activate visium
python -m ipykernel install --user --name visium --display-name "Python (visium)"
python scripts/run_pipeline.py --kernel visium
```

A successful run (about 10–15 minutes) ends with:

```text
PIPELINE PASS — all 10 selected notebooks executed
DIAGNOSTICS PASS — results/diagnostics/diagnostics.json
```

To work step by step instead, run `jupyter lab` and execute `notebooks/01` to `10` in order with the *Python (visium)* kernel. Without conda: `pip install -r requirements.txt` in Python 3.11.

## Input data

The count matrix, positions and H&E image of all four sections are **included in `data/`** (public GEO data, about 56 MB; see *Data and citation*). Everything else is optional; a step that needs a missing file records why it skipped and the pipeline still passes.

| File(s) | Used by | Where to get it |
| --- | --- | --- |
| `GSM9936742_HD-02_filtered_feature_bc_matrix.h5`, `_tissue_positions.parquet`, `_tissue_hires_image.png` | all steps | included (GEO GSM9936742) |
| The same three files for `GSM9936741_HD-01`, `GSM9936743_HD-03`, `GSM9936744_HD-04` | Step 09 (replication) | included (GEO sample pages) |
| `GSM9936742_HD-02_scalefactors_json.json(.gz)` | Step 02 (registration check) | GEO GSM9936742 |
| `annotations/HD-02_bone_annotation.csv` | Step 02 (segmentation accuracy) | your labels, made with `scripts/make_annotation_tool.py` |
| `reference/<name>.h5ad` (scRNA-seq, raw counts, `obs['cell_type']`) | Step 10 (reference-based deconvolution) | e.g. a bone marrow / bone atlas |

If you download files from GEO yourself: GEO serves the `.parquet`, `.png` and `.json` files gzipped; decompress the first two (the JSON may stay `.gz`) and leave `.h5` files as they are.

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
| 09 | Rerun the identical pipeline on HD-01/03/04 and test replication (domain matching by centred profile correlation) |
| 10 | **Deconvolution**: reference-free topic model (K chosen on held-out counts); reference-based NNLS when a reference is supplied |

Shared code is in `src/` (`visium_methods.py`, `section_pipeline.py`, `deconvolution.py`) and is unit-tested in `tests/`. Outputs go to `results/`, which Git ignores.

**Editing notebooks.** Each notebook is paired with a plain-text source in `notebooks/source/` (jupytext, see `jupytext.toml`). Edit either side, then run `jupytext --sync notebooks/*.ipynb`. Before pushing, run `python scripts/check_notebook_sync.py` and `pytest -q tests`.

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
| bone → Osteocyte | replicated (r = 0.91; log2FC 4.9) | replicated (r = 0.92; log2FC 5.4) |
| marrow_0 → Adipocyte | **replicated (r = 0.75)** | **replicated (r = 0.75)** |
| marrow_1 → Osteoclast + Cartilage | not replicated (r = 0.38) | not replicated (r = 0.27) |

Domains are matched by correlating centred domain profiles (held-out counts) across sections; see Step 09.

**Conclusion:** two domains hold across all three analysable sections: the osteocyte-rich bone domain and the adipocyte-rich marrow domain (marrow_0), which is robust within HD-02 and reappears in HD-01 and HD-04. The osteoclast/cartilage marrow domain (marrow_1) is specific to HD-02, and its osteoclast part depends on the count-splitting model.

## Diagnostics

`scripts/run_pipeline.py` ends by checking, on the raw files and independently of the notebooks, the assumptions the methods rely on (`results/diagnostics/diagnostics.json`): grid registration, histology label vs depth, depth removed by normalization, null calibration of the marker test (required), and overdispersion of the counts (advisory: it currently warns that the Poisson assumption of count splitting is violated, see Step 08).

## Limitations

What could not be fixed, and what a reader should keep in mind:

**Data**
- A 56-µm bin contains several cells. Labels describe a domain's dominant program, not a cell type. Only 56-µm bins are public, so 8-µm or cell-level analysis is not possible.
- The tissue was EDTA-decalcified FFPE, which lowers RNA in bone.
- Only two other sections could be used for replication: HD-03's coordinates do not align with its image, and HD-04 lost about a third of its capture area to failed capture. Library IDs suggest two donors (HD-01/03 and HD-02/04); this is not verified. Disease stage, sampling region and donor metadata are not used.

**Image**
- The bone label comes from colour segmentation of one H&E image. Its accuracy is reported only once manual labels are supplied (`scripts/make_annotation_tool.py`); until then it is supported indirectly by its agreement with depth (κ = 0.76).
- Registration is checked indirectly (grid fit, agreement with depth). The absolute scale check against `scalefactors_json` runs only when that file is added.

**Statistics**
- Counts are strongly overdispersed (median NB size ≈ 0.2), so Poisson count splitting leaves some dependence between halves. The NB-thinning check (Step 08) shows which conclusions depend on it: the osteoclast part of marrow_1 does.
- Block-level p-values are approximate. Use them to screen and use fold changes to rank.

**Domains and labels**
- Only coarse marrow domains reproduce; finer ones at higher resolution are listed but not interpreted. Domain boundaries depend on spatial smoothing (no smoothing: ARI 0.11 with the pipeline) and vary with the Leiden seed about as much as with count-splitting noise; consensus clustering recovers the same two marrow domains.
- The number of PCs (30) is a default, checked only by sensitivity (10 PCs give similar domains).
- In the marrow domains no single gene reaches the 2-fold marker rule against the other marrow; their labels rest on curated programs. *COMP* and *COL11A1* (behind the "cartilage" program) are also expressed in fibrous tissue, so labels are hypotheses for histological review.
- marrow_1 does not replicate in HD-01 or HD-04; treat it as specific to HD-02. HD-01 resolves only one reproducible marrow domain, so it cannot separate marrow_0 from marrow_1.

**Deconvolution**
- Held-out likelihood is nearly flat for K = 4–8, so the number of topics is only weakly determined, and the osteocyte topic is the least reproducible between seeds (r = 0.69). No single-cell reference is bundled, so the reference-based route has not been run.

**Applying this to standard Visium data**
This is a case study, not a drop-in pipeline for standard Visium. The statistical reasoning transfers; three parts of the code do not, and have not been tested on standard Visium data:
- *Input.* Standard Visium comes as Space Ranger output (`spatial/tissue_positions.csv`, `scalefactors_json.json`), usually read with `sc.read_visium` or `squidpy.read.visium`. Step 01 reads `.h5`, `.parquet` and `.png` directly.
- *Geometry.* Standard Visium spots are 55-µm circles on a hexagonal lattice, 100 µm apart, with gaps between them. Here the bins are contiguous 56-µm squares, so the neighbour graph (`coord_type="grid"`, square neighbours), smoothing rings and 448-µm blocks (8 × 8 bins) would need to be redefined (e.g. 6 hexagonal neighbours and blocks set in µm).
- *Image overlap.* The bone fraction per bin uses a square footprint fitted to the grid; for Visium spots it should use a circle of `spot_diameter_fullres` from the scalefactors.

**Engineering**
- There is no continuous integration: run `python scripts/check_notebook_sync.py` and `pytest -q tests` before pushing.

## Troubleshooting

| Message | Fix |
| --- | --- |
| `Papermill is not installed` | You are in the wrong environment: run `conda activate visium` |
| `No module named 'skimage'` or `'jupytext'` | Run `conda env update -n visium -f environment.yml` |
| `'csr_array' object has no attribute 'getnnz'` | Packages are newer than pinned: update the environment as above |
| `No such file or directory` (input) | Check the file names in `data/` |
| `OUT OF SYNC` from `check_notebook_sync.py` | Run `jupytext --sync notebooks/*.ipynb` and commit both files |
| A later notebook fails on its own | Run the earlier notebooks first |

## Data and citation

The data are from NCBI GEO series [GSE342703](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE342703), *Spatial transcriptomics reveals microenvironmental heterogeneity in osteoarthritic subchondral bone* (Lin W, Xiao X, Sherman W, Sanchez F, Qiu C, Luo Z, Tian Q, Shen H, Deng H; Tulane University), samples GSM9936741–GSM9936744. They are redistributed in `data/` for convenience. **If you use the data, cite the GEO series and the authors' publication** (not yet listed on GEO at the time of writing); this repository's analyses are not the authors' own.

## Licence

Code, notebooks and documentation: [MIT](LICENSE). The files in `data/` are not covered by this licence; they remain under the terms of their source (NCBI GEO).

References: Lause et al. 2021 *Genome Biol* 22:258 · Neufeld et al. 2024 *Biostatistics* 25:270 · Neufeld, Dharamshi, Gao & Witten 2024 *JMLR* 25:57 (data thinning) · Hennig 2007 *Comput Stat Data Anal* 52:258 · Monti et al. 2003 *Mach Learn* 52:91 · Singhal et al. 2024 *Nat Genet* 56:431 (BANKSY) · Miller et al. 2022 *Nat Commun* 13:2339 (STdeconvolve) · Ruifrok & Johnston 2001 *Anal Quant Cytol Histol* 23:291
