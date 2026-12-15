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
# # 02 · Quality Control and Tissue Compartments
#
# **Goal**: Calculate QC metrics, then label every bin as mineralised bone or marrow **from the H&E image**, and check that label against sequencing depth.
#
# **Input**: results/adata/01_raw.h5ad
#
# **Output**: results/adata/02_qc.h5ad, QC and segmentation figures, summary tables
#
# **Why the label comes from the image.** Bins on trabecular bone carry little RNA. If "bone" were defined by low depth, "bone has little RNA" would be true by definition and nothing about bone could be tested. Here the label is taken from the image alone; depth is used only to check it.
#
# **Note**: QC filtering is not applied; no bins are removed.

# %% [markdown]
# ## 1 · Imports and project paths

# %%
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from scipy import sparse
from importlib.metadata import version
from PIL import Image


def setup_qc_paths():
    """Locate the repository and prepare QC output directories."""
    here = Path.cwd().resolve()
    root = next((p for p in [here, *here.parents]
                 if (p / "data").is_dir() and (p / "results").is_dir()), None)
    if root is None:
        raise FileNotFoundError("Run from the project root or notebooks/ directory")
    input_path = root / "results/adata/01_raw.h5ad"
    output_path = root / "results/adata/02_qc.h5ad"
    figure_dir = root / "results/figures"
    table_dir = root / "results/tables"
    for folder in (output_path.parent, figure_dir, table_dir):
        folder.mkdir(parents=True, exist_ok=True)
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing input: {input_path}. Run 01_data_loading first.")
    return root, input_path, output_path, figure_dir, table_dir


ROOT, INPUT, OUT, FIG, TAB = setup_qc_paths()
print("Python:", sys.executable)
print("Scanpy:", version("scanpy"))
print("Project:", ROOT)
sys.path.insert(0, str(ROOT / "src"))
from visium_methods import fit_grid_basis, segment_bone_matrix, bin_area_fraction, label_compartments, failed_capture_blocks


# %% [markdown]
# ## 2 · Load and validate raw counts
#
# Load the raw AnnData file from Step 1 and verify that the gene expression data and spatial coordinates are valid before calculating QC metrics.

# %%
def load_and_validate_raw(input_path):
    """Read the previous notebook's sparse raw counts and spatial metadata."""
    adata = sc.read_h5ad(input_path)
    assert sparse.issparse(adata.X), "Expected sparse raw counts"
    assert adata.obs_names.is_unique and adata.var_names.is_unique
    assert "spatial" in adata.obsm and adata.obsm["spatial"].shape == (adata.n_obs, 2)
    assert "in_tissue" in adata.obs
    assert np.isfinite(adata.obsm["spatial"]).all()
    assert adata.X.data.size == 0 or np.isfinite(adata.X.data).all()
    assert adata.X.data.size == 0 or (adata.X.data >= 0).all()
    return adata


adata = load_and_validate_raw(INPUT)
print(adata)
print("Tissue flags:", adata.obs["in_tissue"].value_counts(dropna=False).to_dict())


# %% [markdown]
# ## 3 · Calculate per-bin QC metrics
#
# Calculate quality control (QC) metrics for each spatial bin, including total gene counts, the number of detected genes, and the percentage of mitochondrial (MT) gene expression.

# %%
def calculate_bin_qc(adata):
    """Calculate per-bin QC metrics; report missing MT genes as NaN."""
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    n_mt = int(adata.var["mt"].sum())
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"] if n_mt else [],
        percent_top=None, inplace=True, log1p=False,
    )
    if not n_mt:
        adata.obs["pct_counts_mt"] = np.nan
    cols = ["total_counts", "n_genes_by_counts", "pct_counts_mt"]
    return n_mt, cols


n_mt, cols = calculate_bin_qc(adata)
print("Mitochondrial genes detected:", n_mt)
print(adata.obs[cols].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(2).to_string())

# %% [markdown]
# ## 4 · Segment bone matrix in the H&E image
#
# 1. **Grid geometry.** The bin centres are fitted as `origin + row·a + col·b`. A residual well below one pixel shows the bins form a regular grid in image coordinates (scale 1), so each bin's square footprint can be drawn on the image.
# 2. **Pixel segmentation.** Colour deconvolution separates the eosin stain. Mineralised matrix is strongly eosinophilic and the eosin histogram is bimodal, so Otsu's threshold splits matrix from marrow. Small objects (scattered red cells, also eosinophilic) are removed and small holes (osteocyte lacunae) filled.
# 3. **Per-bin bone fraction.** The share of each bin's footprint covered by matrix is stored in `obs['bone_fraction']`. A bin is `bone` when at least half of it is matrix. Bins with 20–80% matrix are flagged `boundary_bin`: at 56 µm many bins straddle a trabecular edge.
#
# The label does not use counts, so it is identical in every count split and independent of the held-out counts used for marker tests.
#
# 4. **Failed-capture blocks.** Low depth is normal for bone, but a whole region with almost no RNA in *every* tissue type points to a technical failure of capture (e.g. a permeabilisation defect). Each bin's depth is divided by the median depth of its own compartment; an 8 × 8-bin block whose median ratio is below 0.25 is flagged `capture_failed` and removed in Section 7. Comparing within tissue type keeps bone-rich blocks, shallow for biological reasons, from being flagged. (HD-02: no bins flagged; in HD-04 the rule removes the lower part of the capture area.)

# %%
BONE_FRACTION_THRESHOLD = 0.5   # bin is "bone" when >= half of its footprint is matrix
BIN_SIZE_UM = 56


def label_compartments_from_histology(adata, root, threshold=BONE_FRACTION_THRESHOLD):
    rgb = np.asarray(Image.open(root / adata.uns["hires_image_relative_path"]).convert("RGB"))
    rows = adata.obs["array_row"].to_numpy()
    cols = adata.obs["array_col"].to_numpy()
    xy = adata.obsm["spatial"]
    origin, a, b, rms = fit_grid_basis(rows, cols, xy)
    step_px = float((np.linalg.norm(a) + np.linalg.norm(b)) / 2)
    assert rms < 1.0, f"Bin centres do not form a regular grid in image space (rms {rms:.2f} px)"
    assert xy.min() > step_px / 2 and (xy[:, 0].max() + step_px / 2) < rgb.shape[1] \
        and (xy[:, 1].max() + step_px / 2) < rgb.shape[0], "Bin footprints extend outside the image"

    mask, threshold_eosin, eosin = segment_bone_matrix(rgb)
    fraction = bin_area_fraction(mask, rows, cols, xy)
    adata.obs["bone_fraction"] = fraction
    adata.obs["compartment"] = pd.Categorical(np.where(fraction >= threshold, "bone", "marrow"),
                                              categories=["bone", "marrow"])
    adata.obs["boundary_bin"] = (fraction > 0.2) & (fraction < 0.8)
    adata.uns["histology_segmentation"] = {
        "method": "eosin channel (rgb2hed) > Otsu threshold; small objects removed, small holes filled",
        "eosin_threshold": threshold_eosin,
        "bone_fraction_threshold": float(threshold),
        "grid_fit_rms_px": rms,
        "bin_step_px": step_px,
        "um_per_px": BIN_SIZE_UM / step_px,
        "matrix_pixel_fraction": float(mask.mean()),
    }
    return rgb, mask


rgb, bone_mask = label_compartments_from_histology(adata, ROOT)
adata.obs["capture_failed"] = failed_capture_blocks(adata.obs["total_counts"].to_numpy(),
                                                    adata.obs["compartment"].to_numpy() == "bone",
                                                    adata.obs["array_row"], adata.obs["array_col"])
seg = adata.uns["histology_segmentation"]
print(f"Grid fit residual: {seg['grid_fit_rms_px']:.3f} px; bin step {seg['bin_step_px']:.2f} px "
      f"({seg['um_per_px']:.2f} µm per pixel)")
print("Bins per compartment:", adata.obs["compartment"].value_counts().to_dict())
print("Boundary bins (20-80% matrix):", int(adata.obs["boundary_bin"].sum()))
print("Bins in failed-capture blocks (removed in Section 7):", int(adata.obs["capture_failed"].sum()))

# %% [markdown]
# ## 5 · Cross-check the histology label against sequencing depth
#
# If the segmentation is right, bins covered by matrix should carry little RNA. Depth is compared with the histology label in two ways: the Spearman correlation of bone fraction with log depth, and agreement with a depth-only label (two-component Gaussian mixture on log10 UMI) measured by Cohen's κ. The pipeline stops if either check fails, because every later step depends on this label.

# %%
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score


def cross_check_with_depth(adata, rgb, mask, figure_dir, table_dir):
    ok = ~adata.obs["capture_failed"].to_numpy()   # failed-capture blocks are not evidence about the label
    depth_bone_all = label_compartments(adata.obs["total_counts"].to_numpy())
    adata.obs["compartment_depth"] = pd.Categorical(np.where(depth_bone_all, "bone", "marrow"),
                                                    categories=["bone", "marrow"])
    adata = adata[ok]
    total = adata.obs["total_counts"].to_numpy()
    log_depth = np.log10(total + 1)
    depth_bone = label_compartments(total)
    hist_bone = adata.obs["compartment"].to_numpy() == "bone"
    rho = float(spearmanr(adata.obs["bone_fraction"], log_depth)[0])
    kappa = float(cohen_kappa_score(hist_bone, depth_bone))
    summary = pd.DataFrame([{
        "bone_bins_histology": int(hist_bone.sum()),
        "bone_bins_depth_mixture": int(depth_bone.sum()),
        "percent_agreement": float((hist_bone == depth_bone).mean()),
        "cohen_kappa": kappa,
        "spearman_bone_fraction_vs_log_depth": rho,
        "median_umi_bone": float(np.median(total[hist_bone])),
        "median_umi_marrow": float(np.median(total[~hist_bone])),
    }])
    summary.to_csv(table_dir / "02_compartment_vs_depth.csv", index=False)

    xy = adata.obsm["spatial"]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.3))
    axes[0].imshow(rgb)
    axes[0].contour(mask, levels=[0.5], colors="#00E5FF", linewidths=0.4)
    axes[0].set_title("H&E with segmented bone matrix (cyan outline)")
    axes[1].imshow(rgb)
    sc_ = axes[1].scatter(xy[:, 0], xy[:, 1], c=adata.obs["bone_fraction"], s=6, marker="s", cmap="cividis",
                          alpha=0.9, linewidths=0)
    fig.colorbar(sc_, ax=axes[1], shrink=0.75, label="Bone fraction of bin")
    axes[1].set_title("Per-bin bone fraction")
    for ax in axes[:2]:
        ax.axis("off")
    axes[2].scatter(adata.obs["bone_fraction"], log_depth, s=2, alpha=0.3, linewidths=0)
    axes[2].axvline(BONE_FRACTION_THRESHOLD, color="crimson", lw=1, label="bone threshold")
    axes[2].set(xlabel="Bone fraction (image only)", ylabel="log10(total UMI + 1)",
                title=f"Spearman {rho:.2f}; kappa vs depth label {kappa:.2f}")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "02_compartment_vs_histology.png", dpi=130)
    plt.show()
    return summary


depth_check = cross_check_with_depth(adata, rgb, bone_mask, FIG, TAB)
print(depth_check.round(3).T.to_string(header=False))
assert depth_check["spearman_bone_fraction_vs_log_depth"].iloc[0] < -0.3, "Bone fraction does not track low depth; check the segmentation"
assert depth_check["cohen_kappa"].iloc[0] > 0.4, "Histology and depth labels disagree; check the segmentation"


# %% [markdown]
# ## 5b · Validate the segmentation and the registration (when the files are present)
#
# Two checks need files that are not part of the core input. Each is skipped, with the reason printed and saved, when its file is missing.
#
# **Accuracy against manual labels.** `scripts/make_annotation_tool.py` draws a fixed, blinded sample of 200 bins (150 at random, 50 at trabecular edges) and builds a labelling page. A person labels each bin by eye as bone, marrow, mixed or unsure; the CSV goes to `data/annotations/<section>_bone_annotation.csv`. Accuracy and Cohen's κ are computed on bins labelled bone or marrow, separately for the random stratum (an unbiased estimate for the section) and the edge stratum (the hard cases), with Wilson 95% intervals.
#
# **Registration against `scalefactors_json`.** Space Ranger records `microns_per_pixel` (full-resolution image) and `tissue_hires_scalef` (full-resolution → hires image). A 56-µm bin should therefore be `56 / microns_per_pixel` pixels apart in full-resolution coordinates, or that times `tissue_hires_scalef` in hires coordinates. Comparing the fitted bin spacing with both tells which pixel space the positions are in, and so whether drawing them on the hires image at scale 1 (as this pipeline does) is right.

# %%
import gzip
import json
from sklearn.metrics import confusion_matrix


def section_prefix(adata):
    return Path(adata.uns["hires_image_relative_path"]).name.replace("_tissue_hires_image.png", "")


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def segmentation_accuracy(adata, root, table_dir):
    section = section_prefix(adata).split("_", 1)[1]
    ann_path = root / "data/annotations" / f"{section}_bone_annotation.csv"
    sample_path = root / "data/annotations" / f"{section}_annotation_sample.csv"
    if not ann_path.exists() or not sample_path.exists():
        msg = f"skipped: {ann_path.relative_to(root)} not found (see scripts/make_annotation_tool.py)"
        pd.DataFrame([{"stratum": "none", "status": msg}]).to_csv(table_dir / "02_segmentation_accuracy.csv", index=False)
        print("Segmentation accuracy", msg)
        return None
    ann = pd.read_csv(ann_path).merge(pd.read_csv(sample_path), on="barcode", how="inner")
    ann = ann[ann["barcode"].isin(adata.obs_names)]
    ann["bone_fraction"] = adata.obs.loc[ann["barcode"], "bone_fraction"].to_numpy()
    ann["predicted"] = np.where(ann["bone_fraction"] >= BONE_FRACTION_THRESHOLD, "bone", "marrow")
    rows = []
    for stratum, sub in [("random (unbiased)", ann[ann["stratum"] == "random"]),
                         ("trabecular edge", ann[ann["stratum"] == "boundary"]), ("all", ann)]:
        clear = sub[sub["label"].isin(["bone", "marrow"])]
        n, k = len(clear), int((clear["label"] == clear["predicted"]).sum())
        lo, hi = wilson(k, n)
        tn, fp, fn, tp = confusion_matrix(clear["label"] == "bone", clear["predicted"] == "bone", labels=[False, True]).ravel() if n else (0, 0, 0, 0)
        rows.append({"stratum": stratum, "n_labelled": len(sub), "n_bone_or_marrow": n,
                     "n_mixed": int((sub["label"] == "mixed").sum()), "n_unsure": int((sub["label"] == "unsure").sum()),
                     "accuracy": k / n if n else np.nan, "accuracy_ci_low": lo, "accuracy_ci_high": hi,
                     "sensitivity_bone": tp / (tp + fn) if tp + fn else np.nan,
                     "specificity_bone": tn / (tn + fp) if tn + fp else np.nan,
                     "cohen_kappa": cohen_kappa_score(clear["label"], clear["predicted"]) if n and clear["label"].nunique() > 1 else np.nan,
                     "median_bone_fraction_of_mixed": float(sub.loc[sub["label"] == "mixed", "bone_fraction"].median())
                     if (sub["label"] == "mixed").any() else np.nan})
    table = pd.DataFrame(rows)
    table.to_csv(table_dir / "02_segmentation_accuracy.csv", index=False)
    print(table.round(3).to_string(index=False))
    return table


def registration_check(adata, root, table_dir, bin_um=BIN_SIZE_UM):
    prefix = section_prefix(adata)
    candidates = [root / "data" / f"{prefix}_scalefactors_json.json", root / "data" / f"{prefix}_scalefactors_json.json.gz"]
    path = next((p for p in candidates if p.exists()), None)
    seg = adata.uns["histology_segmentation"]
    if path is None:
        msg = f"skipped: data/{prefix}_scalefactors_json.json(.gz) not found"
        pd.DataFrame([{"status": msg}]).to_csv(table_dir / "02_registration_check.csv", index=False)
        print("Registration check", msg)
        return None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        sf = json.load(fh)
    mpp = float(sf.get("microns_per_pixel", np.nan))
    hires = float(sf.get("tissue_hires_scalef", np.nan))
    fitted = float(seg["bin_step_px"])
    expected_full = bin_um / mpp
    expected_hires = expected_full * hires
    space = ("hires image pixels" if abs(fitted / expected_hires - 1) < 0.02 else
             "full-resolution pixels" if abs(fitted / expected_full - 1) < 0.02 else "unknown")
    table = pd.DataFrame([{
        "scalefactors_file": path.name, "microns_per_pixel_fullres": mpp, "tissue_hires_scalef": hires,
        "fitted_bin_step_px": fitted, "expected_step_if_fullres_px": expected_full,
        "expected_step_if_hires_px": expected_hires, "positions_are_in": space,
        "scale_1_overlay_on_hires_is_correct": space == "hires image pixels",
        "um_per_hires_px_from_json": mpp / hires, "um_per_px_assumed_from_grid": seg["um_per_px"],
    }])
    table.to_csv(table_dir / "02_registration_check.csv", index=False)
    print(table.round(4).T.to_string(header=False))
    if space != "hires image pixels":
        print("WARNING: positions are not in hires-image pixel space; the image overlay and bone fractions need rescaling.")
    return table


accuracy = segmentation_accuracy(adata, ROOT, TAB)
registration = registration_check(adata, ROOT, TAB)


# %% [markdown]
# ## 6 · QC visualizations
#
# Visualize the distributions of QC metrics, examine the relationship between total counts and detected genes, and explore their spatial patterns across tissue bins.

# %%
def plot_qc_distributions(adata, columns, figure_dir):
    """Plot per-bin QC distributions and counts-vs-genes relationship."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    labels = ["Total UMI counts / bin", "Detected genes / bin", "Mitochondrial counts (%)"]
    for ax, col, label in zip(axes, columns, labels):
        vals = adata.obs[col].dropna().to_numpy()
        if len(vals):
            ax.hist(vals, bins=60)
        else:
            ax.text(.5, .5, "Not available", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel(label)
        ax.set_ylabel("Bins")
    fig.tight_layout()
    fig.savefig(figure_dir / "02_qc_distributions.png", dpi=180, bbox_inches="tight")
    plt.show()

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(adata.obs["total_counts"], adata.obs["n_genes_by_counts"], s=4, alpha=.3)
    ax.set(xlabel="Total UMI counts", ylabel="Detected genes", title="Counts vs genes")
    fig.tight_layout()
    fig.savefig(figure_dir / "02_qc_counts_vs_genes.png", dpi=180, bbox_inches="tight")
    plt.show()


plot_qc_distributions(adata, cols, FIG)


# %%
def plot_spatial_qc(adata, figure_dir):
    """Show QC values at full-resolution coordinates, without image overlay."""
    xy = adata.obsm["spatial"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col in zip(axes, ["total_counts", "n_genes_by_counts"]):
        dots = ax.scatter(
            xy[:, 0], xy[:, 1], c=np.log1p(adata.obs[col].to_numpy()),
            s=5, cmap="viridis", rasterized=True,
        )
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="box")
        ax.set(xlabel="Fullres pixel X", ylabel="Fullres pixel Y", title=f"log1p({col})")
        fig.colorbar(dots, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(figure_dir / "02_qc_spatial_coordinates_only.png", dpi=180, bbox_inches="tight")
    plt.show()


plot_spatial_qc(adata, FIG)

# %% [markdown]
# ## 7 · Filtering configuration
#
# Configure optional QC filtering criteria based on total counts, detected genes, and mitochondrial gene percentage. By default, filtering is disabled, and all spatial bins are retained.

# %%
# Adjustable QC policy — intentionally no filtering by default.
APPLY_FILTERS = False
MIN_COUNTS = 100
MIN_GENES = 50
MAX_PCT_MT = 25.0
REQUIRE_IN_TISSUE = False


def apply_optional_qc_filters(adata, n_mt, apply_filters=False,
                              min_counts=100, min_genes=50,
                              max_pct_mt=25.0, require_in_tissue=False):
    """Return filtered data and a report; by default retain every bin."""
    keep = ~adata.obs["capture_failed"].to_numpy()   # always removed: no usable RNA (Section 4)
    if apply_filters:
        keep &= adata.obs["total_counts"].to_numpy() >= min_counts
        keep &= adata.obs["n_genes_by_counts"].to_numpy() >= min_genes
        if n_mt:
            keep &= adata.obs["pct_counts_mt"].to_numpy() <= max_pct_mt
        if require_in_tissue:
            keep &= adata.obs["in_tissue"].to_numpy() == 1

    report = pd.DataFrame([{
        "input_bins": adata.n_obs,
        "retained_bins": int(keep.sum()),
        "removed_bins": int((~keep).sum()),
        "removed_failed_capture": int(adata.obs["capture_failed"].sum()),
        "apply_filters": apply_filters,
        "min_counts": min_counts if apply_filters else "not_applied",
        "min_genes": min_genes if apply_filters else "not_applied",
        "max_pct_mt": max_pct_mt if apply_filters and n_mt else "not_applied",
        "require_in_tissue": require_in_tissue if apply_filters else "not_applied",
        "mitochondrial_genes_found": n_mt,
    }])
    assert keep.any(), "No bins remain; review thresholds"
    filtered = adata[keep].copy()
    filtered.uns["qc_filter_policy"] = {
        "applied": bool(apply_filters),
        "min_counts": int(min_counts),
        "min_genes": int(min_genes),
        "max_pct_mt": float(max_pct_mt),
        "require_in_tissue": bool(require_in_tissue),
        "mitochondrial_genes_found": int(n_mt),
    }
    return filtered, report


adata_qc, report = apply_optional_qc_filters(
    adata, n_mt, apply_filters=APPLY_FILTERS,
    min_counts=MIN_COUNTS, min_genes=MIN_GENES,
    max_pct_mt=MAX_PCT_MT, require_in_tissue=REQUIRE_IN_TISSUE,
)
print(report.to_string(index=False))


# %% [markdown]
# ## 8 · Save outputs and verify reload
#
# Save the QC metrics, filtering report, and updated AnnData file, then reload the saved data to verify its integrity for the next analysis step.

# %%
def save_and_verify_qc(adata, adata_qc, report, columns, table_dir, output_path):
    """Save the QC reports and raw-count AnnData, then verify reload."""
    adata.obs[columns + ["in_tissue", "compartment", "bone_fraction", "boundary_bin", "capture_failed", "compartment_depth"]].to_csv(
        table_dir / "02_qc_metrics_all_bins.csv", index_label="barcode"
    )
    report.to_csv(table_dir / "02_qc_filter_report.csv", index=False)
    adata_qc.write_h5ad(output_path)
    check = sc.read_h5ad(output_path)
    assert check.shape == adata_qc.shape
    assert check.obs_names.equals(adata_qc.obs_names)
    assert np.array_equal(check.obsm["spatial"], adata_qc.obsm["spatial"])
    assert sparse.issparse(check.X)
    assert "total_counts" in check.obs and "n_genes_by_counts" in check.obs
    assert "compartment" in check.obs and "bone_fraction" in check.obs
    return check


check = save_and_verify_qc(adata, adata_qc, report, cols, TAB, OUT)
print("PASS — 02_quality_control completed")
print("Output:", OUT.relative_to(ROOT))
print("AnnData:", check.shape)
print("Filters applied:", APPLY_FILTERS)

# %% [markdown]
# ### Next: 03. Normalization
# In `03_normalization.ipynb`, counts are split into training and test halves and a Pearson-residual PCA is built from the training half.
#
# **Input**: results/adata/02_qc.h5ad
