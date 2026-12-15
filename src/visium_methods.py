"""Shared methods for the Visium HD tutorial.

Every notebook that defines groups, checks their stability or tests markers imports
from here, so the reported result and its checks always run the same code.

Sections
1. Count splitting
2. Compartments (histology segmentation; depth mixture as a cross-check)
3. Pearson-residual PCA
4. Spatial grid, compartment-aware smoothing and clustering
5. Stability (ARI, per-domain Jaccard)
6. Depth diagnostics
7. Spatial-block pseudobulk tests on held-out counts
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse, stats
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture


# 1. Count splitting
def estimate_nb_size(counts, min_size: float = 0.01, max_size: float = 1e4) -> np.ndarray:
    """Per-gene negative-binomial size r (variance = mu + mu^2 / r), method of moments.

    Expected counts are mu_ij = n_i * p_j (bin depth times gene share), so the
    estimate allows for depth. Genes with no excess variance get `max_size`
    (close to Poisson).
    """
    counts = sparse.csr_matrix(counts, dtype=np.float64)
    n_i = np.asarray(counts.sum(axis=1)).ravel()
    total = n_i.sum()
    p_j = np.asarray(counts.sum(axis=0)).ravel() / total
    sum_x2 = np.asarray(counts.multiply(counts).sum(axis=0)).ravel()
    sum_xn = np.asarray(counts.T @ n_i).ravel()
    sum_mu = p_j * total
    sum_mu2 = p_j ** 2 * (n_i ** 2).sum()
    excess = sum_x2 - 2 * p_j * sum_xn + sum_mu2 - sum_mu
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = excess / sum_mu2
    size = np.where(phi > 0, 1.0 / phi, max_size)
    return np.clip(np.nan_to_num(size, nan=max_size, posinf=max_size), min_size, max_size)


def split_counts(counts, seed: int = 42, p: float = 0.5, method: str = "poisson", nb_size=None):
    """Split counts into train + test halves that add up to the counts.

    method="poisson": binomial thinning (Neufeld et al. 2024). Each count goes to
        train with probability p. The halves are independent for Poisson counts.
    method="nb": negative-binomial data thinning (Neufeld, Dharamshi, Gao & Witten,
        JMLR 2024). For a count x of gene j with NB size r_j, the train share is
        Binomial(x, q) with q ~ Beta(p * r_j, (1 - p) * r_j). The halves are
        independent NB(p r_j) and NB((1-p) r_j) for overdispersed counts, which
        binomial thinning does not give. `nb_size` defaults to `estimate_nb_size`.
    Groups are built on `train`; markers are tested on `test`.
    """
    counts = sparse.csr_matrix(counts)
    rng = np.random.default_rng(seed)
    x = np.rint(counts.data).astype(np.int64)
    if method == "poisson":
        share = np.full(x.shape, p)
    elif method == "nb":
        size = estimate_nb_size(counts) if nb_size is None else np.asarray(nb_size, dtype=float)
        r = size[counts.indices]
        share = rng.beta(p * r, (1 - p) * r)
    else:
        raise ValueError(f"Unknown split method {method!r}")
    train = counts.copy()
    train.data = rng.binomial(x, share).astype(counts.dtype)
    test = counts.copy()
    test.data = (counts.data - train.data).astype(counts.dtype)
    train.eliminate_zeros()
    test.eliminate_zeros()
    if (train + test - counts).count_nonzero() != 0:
        raise ValueError("Split halves do not add up to the counts")
    return train, test


# 2. Compartments
def label_compartments(totals, seed: int = 42) -> np.ndarray:
    """Depth-only label: 2-component Gaussian mixture on log10(total UMI + 1).

    Returns True for the low-depth component. Used only as a cross-check of the
    histology label, because a label defined by depth makes "bone has little RNA"
    true by definition.
    """
    x = np.log10(np.asarray(totals, dtype=float) + 1).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=seed).fit(x)
    low = int(np.argmin(gmm.means_.ravel()))
    return gmm.predict(x) == low


def fit_grid_basis(array_row, array_col, xy):
    """Least-squares map from grid indices to image pixels: xy = origin + row*a + col*b.

    Returns (origin, a, b, rms_residual_px). A small residual shows the bins form a
    regular grid in image space, so a bin's footprint can be drawn from a and b.
    """
    design = np.c_[np.ones(len(array_row)), array_row, array_col].astype(float)
    coef, *_ = np.linalg.lstsq(design, np.asarray(xy, dtype=float), rcond=None)
    resid = np.asarray(xy, dtype=float) - design @ coef
    return coef[0], coef[1], coef[2], float(np.sqrt((resid ** 2).sum(axis=1).mean()))


def segment_bone_matrix(rgb, sigma: float = 2.0, min_object_px: int = 200, max_hole_px: int = 200):
    """Pixel mask of eosin-dense bone matrix in an H&E image.

    1. Colour deconvolution (Ruifrok & Johnston) to the eosin channel.
    2. Gaussian smoothing, then Otsu's threshold (the eosin histogram is bimodal:
       mineralised matrix vs fat/haematopoietic marrow).
    3. Remove objects smaller than `min_object_px` (scattered red cells, which are
       also eosinophilic) and fill holes smaller than `max_hole_px` (osteocyte lacunae).
    Returns (mask, threshold, eosin).
    """
    from scipy import ndimage
    from skimage.color import rgb2hed
    from skimage.filters import gaussian, threshold_otsu

    def drop_small(m, min_px):
        # Connected components smaller than min_px are removed (same rule in every skimage version).
        lab, n = ndimage.label(m)
        if n == 0:
            return m
        sizes = np.bincount(lab.ravel())
        keep = sizes >= min_px
        keep[0] = False
        return keep[lab]

    eosin = gaussian(rgb2hed(np.asarray(rgb)[..., :3])[..., 1], sigma=sigma)
    threshold = float(threshold_otsu(eosin))
    mask = drop_small(eosin > threshold, min_object_px)
    mask = ~drop_small(~mask, max_hole_px)      # fill holes smaller than max_hole_px
    return mask, threshold, eosin


def bin_area_fraction(mask, array_row, array_col, xy, n_samples: int = 9) -> np.ndarray:
    """Fraction of each bin's square footprint covered by `mask`.

    The footprint is spanned by the fitted grid vectors, so a rotated grid is
    handled. It is sampled on an n_samples x n_samples lattice of points.
    """
    origin, a, b, _ = fit_grid_basis(array_row, array_col, xy)
    centres = origin + np.outer(array_row, a) + np.outer(array_col, b)
    offsets = (np.arange(n_samples) + 0.5) / n_samples - 0.5
    du, dv = np.meshgrid(offsets, offsets, indexing="ij")
    pts = centres[:, None, :] + du.ravel()[None, :, None] * a + dv.ravel()[None, :, None] * b
    cols = np.clip(np.rint(pts[..., 0]).astype(int), 0, mask.shape[1] - 1)
    rows = np.clip(np.rint(pts[..., 1]).astype(int), 0, mask.shape[0] - 1)
    return mask[rows, cols].mean(axis=1)


def failed_capture_blocks(totals, bone, array_row, array_col, block: int = 8, min_ratio: float = 0.25) -> np.ndarray:
    """Flag bins in blocks where capture failed, judged against each bin's own tissue type.

    Each bin's depth is divided by the section-wide median depth of its compartment
    (bone or marrow, from histology). A block of block x block bins is flagged when
    the median of these ratios is below `min_ratio`: its bins carry less than a
    quarter of the RNA typical for their tissue, whichever tissue it is. Comparing
    within tissue type keeps bone-rich blocks, which are shallow for biological
    reasons, from being flagged. Returns a boolean array (True = failed).
    """
    totals = np.asarray(totals, dtype=float)
    bone = np.asarray(bone, dtype=bool)
    ratio = np.empty_like(totals)
    for m in (bone, ~bone):
        if m.any():
            ratio[m] = totals[m] / max(np.median(totals[m]), 1.0)
    blocks = spatial_blocks(array_row, array_col, block)
    block_median = pd.Series(ratio).groupby(blocks).median()
    return block_median.reindex(blocks).to_numpy() < min_ratio


# 3. Pearson-residual PCA
def pearson_pca(counts, n_top_genes: int = 2000, n_comps: int = 50, theta: float = 100, seed: int = 42):
    """HVGs and PCA from analytic Pearson residuals of raw counts (Lause et al. 2021).

    Bins with no counts in the selected genes have undefined residuals; they get a
    zero PCA row and `usable` is False. Returns (pcs, usable, hvg_mask,
    residual_variances, variance_ratio).
    """
    counts = sparse.csr_matrix(counts)
    n_obs = counts.shape[0]
    usable = np.asarray(counts.sum(axis=1)).ravel() > 0
    tmp = sc.AnnData(counts[usable].copy())
    sc.experimental.pp.highly_variable_genes(tmp, flavor="pearson_residuals", n_top_genes=n_top_genes, theta=theta)
    hvg = tmp.var["highly_variable"].to_numpy()
    residual_variances = tmp.var["residual_variances"].to_numpy()
    hv = tmp[:, hvg].copy()
    has_hvg_counts = np.asarray(hv.X.sum(axis=1)).ravel() > 0
    hv = hv[has_hvg_counts].copy()
    idx = np.flatnonzero(usable)[has_hvg_counts]
    usable = np.zeros(n_obs, dtype=bool)
    usable[idx] = True
    sc.experimental.pp.normalize_pearson_residuals(hv, theta=theta)
    if not np.isfinite(hv.X).all():
        raise ValueError("Non-finite Pearson residuals")
    sc.pp.pca(hv, n_comps=n_comps, svd_solver="arpack", random_state=seed)
    pcs = np.zeros((n_obs, n_comps), dtype=np.float32)
    pcs[usable] = hv.obsm["X_pca"]
    return pcs, usable, hvg, residual_variances, np.asarray(hv.uns["pca"]["variance_ratio"])


def pearson_residuals_subset(counts, gene_idx, theta: float = 100, clip: float | None = None) -> np.ndarray:
    """Analytic Pearson residuals for a subset of genes (dense bins x len(gene_idx)).

    Expected counts use all genes (mu_ij = n_i * p_j), so the result matches the
    full-matrix residuals restricted to these columns. Bins with zero counts get 0.
    """
    counts = sparse.csr_matrix(counts)
    n_i = np.asarray(counts.sum(axis=1)).ravel()
    p_j = np.asarray(counts.sum(axis=0)).ravel() / n_i.sum()
    y = counts[:, gene_idx].toarray().astype(np.float64)
    mu = np.outer(n_i, p_j[gene_idx])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (y - mu) / np.sqrt(mu + mu ** 2 / theta)
    r[~np.isfinite(r)] = 0.0
    if clip is None:
        clip = np.sqrt(counts.shape[0])
    return np.clip(r, -clip, clip)


# 4. Grid, smoothing, clustering
def grid_adjacency(array_row, array_col, groups=None) -> sparse.csr_matrix:
    """Symmetric 4-neighbour adjacency on the square bin grid.

    With `groups`, only neighbours in the same group are connected (used to keep
    smoothing inside a compartment).
    """
    r = np.asarray(array_row, dtype=int)
    c = np.asarray(array_col, dtype=int)
    g = None if groups is None else np.asarray(groups)
    lookup = {(i, j): k for k, (i, j) in enumerate(zip(r, c))}
    rows, cols = [], []
    for k, (i, j) in enumerate(zip(r, c)):
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = lookup.get((i + di, j + dj))
            if n is not None and (g is None or g[n] == g[k]):
                rows.append(k)
                cols.append(n)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(r), len(r)))


def smooth_embedding(emb, adjacency, rings: int = 2) -> np.ndarray:
    """Average each bin's embedding with its grid neighbours, `rings` times."""
    out = np.asarray(emb, dtype=np.float64)
    if rings <= 0:
        return out.astype(np.float32)
    a = adjacency + sparse.identity(adjacency.shape[0], format="csr")
    a = sparse.diags(1.0 / np.asarray(a.sum(axis=1)).ravel()) @ a
    for _ in range(rings):
        out = a @ out
    return np.asarray(out, dtype=np.float32)


def leiden_labels(emb, n_neighbors: int = 15, resolution: float = 0.2, seed: int = 42) -> np.ndarray:
    """Leiden on an exact kNN graph (scikit-learn) of `emb`; returns string labels."""
    t = sc.AnnData(np.zeros((emb.shape[0], 1), dtype=np.float32))
    t.obsm["rep"] = np.ascontiguousarray(emb, dtype=np.float32)
    sc.pp.neighbors(t, n_neighbors=n_neighbors, use_rep="rep", random_state=seed, transformer="sklearn")
    sc.tl.leiden(t, resolution=resolution, flavor="igraph", directed=False, random_state=seed)
    return t.obs["leiden"].astype(str).to_numpy()


def compartment_domains(emb, bone, n_pcs: int = 30, resolution: float = 0.2,
                        n_neighbors: int = 15, seed: int = 42) -> pd.Categorical:
    """Bone bins form one domain; marrow bins are clustered with Leiden.

    Marrow domains are renumbered by size (marrow_0 is the largest), so labels from
    different splits are named consistently and the names do not depend on Leiden's
    internal order.
    """
    bone = np.asarray(bone, dtype=bool)
    labels = np.full(bone.shape[0], "bone", dtype=object)
    sub = leiden_labels(np.asarray(emb)[~bone, :n_pcs], n_neighbors=n_neighbors, resolution=resolution, seed=seed)
    order = pd.Series(sub).value_counts().index
    rename = {old: f"marrow_{i}" for i, old in enumerate(order)}
    labels[~bone] = np.array([rename[s] for s in sub], dtype=object)
    return pd.Categorical(labels, categories=["bone", *[rename[o] for o in order]])


def embed_split(counts, split_seed: int, n_top_genes: int = 2000, theta: float = 100,
                n_comps: int = 50, pca_seed: int = 42, method: str = "poisson"):
    """Pearson-residual PCA of the training half of one count split. Returns (pcs, usable)."""
    train, _ = split_counts(counts, seed=split_seed, method=method)
    pcs, usable, *_ = pearson_pca(train, n_top_genes=n_top_genes, n_comps=n_comps, theta=theta, seed=pca_seed)
    return pcs, usable


def banksy_features(pcs, adjacency, lam: float = 0.8, rings: int = 2) -> np.ndarray:
    """BANKSY-style features (Singhal et al., Nat Genet 2024), simplified.

    Each bin's own PCs are concatenated with the mean PCs of its neighbourhood
    (grid neighbours within `rings` steps), weighted sqrt(1 - lam) and sqrt(lam).
    lam = 0.8 is BANKSY's setting for domains. The azimuthal-gradient features
    of the full method are left out. Unlike the pipeline's smoothing, a bin keeps
    its own profile as a separate block of features.
    """
    a = adjacency.copy()
    reach = a.copy()
    for _ in range(rings - 1):
        reach = reach + reach @ a
    reach = (reach > 0).astype(float)
    reach.setdiag(0)
    reach.eliminate_zeros()
    deg = np.asarray(reach.sum(axis=1)).ravel()
    neigh = sparse.diags(1.0 / np.maximum(deg, 1)) @ reach @ np.asarray(pcs, dtype=np.float64)
    return np.hstack([np.sqrt(1 - lam) * np.asarray(pcs, dtype=np.float64), np.sqrt(lam) * neigh]).astype(np.float32)


def consensus_labels(label_sets, k: int):
    """Consensus clustering (Monti et al. 2003): average-linkage on 1 - co-assignment.

    `label_sets` are labelings of the same bins (e.g. count splits x Leiden seeds).
    Returns (labels named by size, per-bin certainty = mean co-assignment with the
    bin's own consensus cluster).
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    sets = [pd.factorize(np.asarray(l))[0] for l in label_sets]
    n = len(sets[0])
    co = np.zeros((n, n), dtype=np.float32)
    for l in sets:
        onehot = sparse.csr_matrix((np.ones(n, dtype=np.float32), (np.arange(n), l)))
        co += (onehot @ onehot.T).toarray()
    co /= len(sets)
    dist = 1.0 - co
    np.fill_diagonal(dist, 0.0)
    z = linkage(squareform(dist, checks=False), method="average")
    raw = fcluster(z, t=k, criterion="maxclust")
    order = pd.Series(raw).value_counts().index
    rename = {old: i for i, old in enumerate(order)}
    lab = np.array([rename[r] for r in raw])
    certainty = np.array([co[i, lab == lab[i]].mean() for i in range(n)])
    return lab, certainty


# 5. Stability
def mean_pairwise_ari(label_sets) -> float:
    """Mean adjusted Rand index over all pairs of labelings."""
    return float(np.mean(pairwise_ari(label_sets)))


def pairwise_ari(label_sets) -> np.ndarray:
    """ARI for every pair of labelings."""
    return np.array([adjusted_rand_score(a, b) for a, b in combinations(list(label_sets), 2)])


def domain_jaccard(reference, other) -> pd.Series:
    """For each reference domain, the best Jaccard overlap with any domain of `other`.

    Hennig (2007): < 0.5 the domain dissolves, 0.5-0.75 it is a pattern but its
    boundary is uncertain, > 0.75 it is stable.
    """
    reference = np.asarray(reference).astype(str)
    other = np.asarray(other).astype(str)
    out = {}
    for d in pd.unique(reference):
        a = reference == d
        out[d] = max(np.logical_and(a, other == k).sum() / np.logical_or(a, other == k).sum()
                     for k in pd.unique(other))
    return pd.Series(out)


def stability_class(median_jaccard: float) -> str:
    if median_jaccard >= 0.75:
        return "stable"
    if median_jaccard >= 0.5:
        return "pattern, uncertain boundary"
    return "unstable"


# 6. Depth diagnostics
def depth_r2(emb, log_depth, mask=None) -> float:
    """R^2 of log depth regressed on the columns of `emb` (with intercept)."""
    emb = np.asarray(emb, dtype=float)
    y = np.asarray(log_depth, dtype=float)
    if mask is not None:
        emb, y = emb[mask], y[mask]
    design = np.c_[np.ones(len(y)), emb]
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    return float(1 - resid.var() / y.var())


def residualize(emb, covariate, mask=None) -> np.ndarray:
    """Remove the linear effect of `covariate` from every column of `emb`, fitted within `mask`."""
    emb = np.asarray(emb, dtype=np.float64).copy()
    x = np.asarray(covariate, dtype=float)
    m = np.ones(len(x), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    design = np.c_[np.ones(m.sum()), x[m]]
    coef, *_ = np.linalg.lstsq(design, emb[m], rcond=None)
    emb[m] -= design @ coef
    return emb.astype(np.float32)


def variance_explained_by_groups(values, groups) -> float:
    """Share of the variance of `values` explained by group means (eta squared)."""
    values = np.asarray(values, dtype=float)
    means = pd.Series(values).groupby(np.asarray(groups)).transform("mean").to_numpy()
    return float(means.var() / values.var())


# 7. Spatial-block pseudobulk tests
def spatial_blocks(array_row, array_col, block: int = 8) -> np.ndarray:
    """Assign each bin to a square block of block x block bins."""
    r = np.asarray(array_row, dtype=int) // block
    c = np.asarray(array_col, dtype=int) // block
    return r * (c.max() + 1) + c


def contrast_reference(labels, domain, bone: str = "bone") -> np.ndarray:
    """Bins a domain is compared with (the "rest" of a domain-vs-rest test).

    - bone is compared with all marrow bins;
    - a marrow domain is compared with the *other marrow* bins only.

    Comparing a marrow domain with everything else would mix in bone, and any
    marrow program is higher in marrow than in mineralised bone: a program would
    look specific to the domain when it only marks "marrow, not bone".
    """
    labels = np.asarray(labels).astype(str)
    if str(domain) == bone:
        return labels != bone
    return (labels != bone) & (labels != str(domain))


def paired_block_pseudobulk(counts, labels, blocks, group, min_bins: int = 3, min_blocks: int = 8,
                            min_total_count: int = 30, gene_names=None, totals=None,
                            reference=None) -> pd.DataFrame:
    """Domain-vs-rest test on pseudobulk counts, paired within spatial blocks.

    For every block that holds at least `min_bins` bins of the domain and of the
    rest, counts of each side are summed (pseudobulk). Per block and gene, with n
    counts of the gene in the block and library sizes Lg (domain) and Lr (rest),
    the expected domain count under "no difference" is n * q with q = Lg / (Lg + Lr).
    The block residual e_b = y_domain - n * q has expected value exactly 0 under
    the null for any depth, so a shallow domain (bone) and a deep one are compared
    without the bias that log-CPM of small counts has.

    Test: a score test with a cluster-robust variance, the blocks being the
    clusters: T = sum_b e_b / sqrt(sum_b e_b^2), referred to a t distribution with
    (blocks - 1) degrees of freedom. The variance is estimated from the spread of
    the residuals between blocks, so overdispersion is allowed for. (A signed-rank
    test is not used: e_b is skewed when one side of a block is small, and a
    signed-rank test then rejects although the mean is 0; this was seen in a
    random-label null check.)

    Why blocks: summing bins makes low-depth domains testable without a per-bin
    detection rule; pairing inside a block compares a domain with its own
    surroundings, so gradients across the section cancel; blocks are far less
    dependent than single bins (p-values remain approximate: use them to screen,
    and rank by effect size).

    Genes are tested if they have >= `min_total_count` counts in the paired blocks
    (both sides together, so the filter ignores the direction of change).
    BH adjustment is over tested genes. Effect size: log2 ratio of pooled CPMs.
    `totals` (per-bin totals over all genes) sets library sizes when `counts`
    holds only some columns, e.g. program meta-genes.
    `reference` (boolean per bin) restricts the "rest" to those bins, e.g. from
    `contrast_reference`; bins in neither side are ignored. Default: all other bins.
    Returns an empty frame with the reason in `attrs` when the domain has fewer
    than `min_blocks` usable blocks.
    """
    counts = sparse.csr_matrix(counts)
    labels = np.asarray(labels).astype(str)
    blocks = np.asarray(blocks)
    in_g = labels == str(group)
    in_r = ~in_g if reference is None else (~in_g & np.asarray(reference, dtype=bool))
    keep_blocks = []
    for b in np.unique(blocks):
        m = blocks == b
        if (m & in_g).sum() >= min_bins and (m & in_r).sum() >= min_bins:
            keep_blocks.append(b)
    if len(keep_blocks) < min_blocks:
        out = pd.DataFrame()
        out.attrs["reason"] = (f"only {len(keep_blocks)} blocks with >= {min_bins} bins of the domain "
                               f"and of the rest (need {min_blocks})")
        out.attrs["n_blocks"] = len(keep_blocks)
        return out

    tot = np.asarray(counts.sum(axis=1)).ravel() if totals is None else np.asarray(totals, dtype=float)

    def block_sums(sel):
        rows, libs = [], []
        for b in keep_blocks:
            idx = np.flatnonzero((blocks == b) & sel)
            rows.append(np.asarray(counts[idx].sum(axis=0)).ravel())
            libs.append(tot[idx].sum())
        return np.vstack(rows).astype(np.float64), np.asarray(libs, dtype=np.float64)

    (yg, lg), (yr, lr) = block_sums(in_g), block_sums(in_r)
    n = yg + yr
    tested = n.sum(axis=0) >= min_total_count
    yg_t, n_t = yg[:, tested], n[:, tested]
    q = (lg / (lg + lr))[:, None]
    resid = yg_t - n_t * q                       # observed minus expected domain counts, per block
    score = resid.sum(axis=0)
    robust_se = np.sqrt((resid ** 2).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(robust_se > 0, score / robust_se, 0.0)
    n_b = len(keep_blocks)
    pvals = 2 * stats.t.sf(np.abs(t), df=n_b - 1)
    informative = np.maximum((n_t > 0).sum(axis=0), 1)
    pseudo = 0.5  # counts; keeps the pooled ratio finite for genes absent on one side
    cpm_g = (yg_t.sum(axis=0) + pseudo) / lg.sum() * 1e6
    cpm_r = (yr[:, tested].sum(axis=0) + pseudo) / lr.sum() * 1e6
    names = np.asarray(gene_names if gene_names is not None else np.arange(counts.shape[1]))
    out = pd.DataFrame({
        "gene": names[tested],
        "log2fc_pooled": np.log2(cpm_g / cpm_r),
        "frac_blocks_up": (resid > 0).sum(axis=0) / informative,
        "robust_t": t,
        "n_informative_blocks": (n_t > 0).sum(axis=0),
        "count_domain": yg_t.sum(axis=0),
        "count_rest": yr[:, tested].sum(axis=0),
        "cpm_domain": cpm_g,
        "cpm_rest": cpm_r,
        "pval": pvals,
    })
    out["padj"] = stats.false_discovery_control(out["pval"].to_numpy(), method="bh")
    out["n_blocks"] = len(keep_blocks)
    out = out.sort_values("log2fc_pooled", ascending=False).reset_index(drop=True)
    out.attrs["n_blocks"] = len(keep_blocks)
    return out


def program_counts(counts, gene_names, programs: dict) -> tuple[sparse.csr_matrix, list, dict]:
    """Sum each program's genes into one 'meta-gene' column (bins x programs).

    Summing counts (rather than averaging normalised values) keeps the program on the
    count scale, so it can go through the same pseudobulk test as a single gene.
    """
    counts = sparse.csr_matrix(counts)
    gene_index = pd.Index(gene_names)
    cols, names, used = [], [], {}
    for name, genes in programs.items():
        present = [g for g in genes if g in gene_index]
        used[name] = present
        if len(present) >= 2:
            cols.append(np.asarray(counts[:, gene_index.get_indexer(present)].sum(axis=1)).ravel())
            names.append(name)
    return sparse.csr_matrix(np.column_stack(cols)), names, used
