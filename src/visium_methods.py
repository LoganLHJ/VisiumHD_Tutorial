from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture


def split_counts(counts, seed: int = 42, p: float = 0.5):
    #Count splitting by binomial thinning: counts = train + test
    # Each count is split independently, so for Poisson-like data the two halves are independent. Clusters are built on `train`, markers tested on `test`
    counts = sparse.csr_matrix(counts)
    rng = np.random.default_rng(seed)
    train = counts.copy()
    train.data = rng.binomial(np.rint(counts.data).astype(np.int64), p).astype(counts.dtype)
    test = counts.copy()
    test.data = (counts.data - train.data).astype(counts.dtype)
    train.eliminate_zeros()
    test.eliminate_zeros()
    if (train + test - counts).count_nonzero() != 0:
        raise ValueError("Split halves do not add up to the counts")
    return train, test


def label_compartments(totals, seed: int = 42) -> np.ndarray:
    # Two-component Gaussian mixture on log10(total UMI + 1).
    # Returns a boolean array: True for the low-depth component ("bone"), False for the high-depth component ("marrow").
    x = np.log10(np.asarray(totals, dtype=float) + 1).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=seed).fit(x)
    low = int(np.argmin(gmm.means_.ravel()))
    return gmm.predict(x) == low


def pearson_pca(counts, n_top_genes: int = 2000, n_comps: int = 50, theta: float = 100, seed: int = 42):
    # HVGs and PCA from analytic Pearson residuals of raw counts.
    # Bins with no counts, or no counts in the selected genes, have undefined residuals; they get a zero PCA row and `usable` is False for them. Returns (pcs, usable, hvg_mask, residual_variances, variance_ratio).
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


def grid_adjacency(array_row, array_col) -> sparse.csr_matrix:
    # Symmetric 4-neighbour adjacency on the square bin grid
    r = np.asarray(array_row, dtype=int)
    c = np.asarray(array_col, dtype=int)
    lookup = {(i, j): k for k, (i, j) in enumerate(zip(r, c))}
    rows, cols = [], []
    for k, (i, j) in enumerate(zip(r, c)):
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = lookup.get((i + di, j + dj))
            if n is not None:
                rows.append(k)
                cols.append(n)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(r), len(r)))


def smooth_embedding(emb, adjacency, rings: int = 2) -> np.ndarray:
    # Average each bin's embedding with its grid neighbours, `rings` times
    out = np.asarray(emb, dtype=np.float64)
    if rings <= 0:
        return out.astype(np.float32)
    a = adjacency + sparse.identity(adjacency.shape[0], format="csr")
    a = sparse.diags(1.0 / np.asarray(a.sum(axis=1)).ravel()) @ a
    for _ in range(rings):
        out = a @ out
    return np.asarray(out, dtype=np.float32)


def leiden_labels(emb, n_neighbors: int = 15, resolution: float = 0.2, seed: int = 42) -> np.ndarray:
    #Leiden on an exact kNN graph (sklearn) of `emb`; returns string labels
    t = sc.AnnData(np.zeros((emb.shape[0], 1), dtype=np.float32))
    t.obsm["rep"] = np.ascontiguousarray(emb, dtype=np.float32)
    sc.pp.neighbors(t, n_neighbors=n_neighbors, use_rep="rep", random_state=seed, transformer="sklearn")
    sc.tl.leiden(t, resolution=resolution, flavor="igraph", directed=False, random_state=seed)
    return t.obs["leiden"].astype(str).to_numpy()


def compartment_domains(emb, bone, n_pcs: int = 30, resolution: float = 0.2,
                        n_neighbors: int = 15, seed: int = 42) -> pd.Categorical:
    # Bone bins form one domain; marrow bins are clustered with Leiden
    # Bone is not subclustered: with about 25 UMIs per bin its subclusters do not reproduce across count splits (checked in Step 08)
    bone = np.asarray(bone, dtype=bool)
    labels = np.full(bone.shape[0], "bone", dtype=object)
    sub = leiden_labels(np.asarray(emb)[~bone, :n_pcs], n_neighbors=n_neighbors, resolution=resolution, seed=seed)
    labels[~bone] = np.array([f"marrow_{s}" for s in sub], dtype=object)
    marrow = sorted({s for s in labels if s != "bone"}, key=lambda s: int(s.split("_")[1]))
    return pd.Categorical(labels, categories=["bone", *marrow])


def prepare_split(counts, array_row, array_col, split_seed: int, n_top_genes: int = 2000,
                  theta: float = 100, rings: int = 2, pca_seed: int = 42):
    # Everything the clustering needs from one count split. Returns (bone, smoothed_pcs, pcs, usable) built from the training half only
    train, _ = split_counts(counts, seed=split_seed)
    bone = label_compartments(np.asarray(train.sum(axis=1)).ravel(), seed=pca_seed)
    pcs, usable, *_ = pearson_pca(train, n_top_genes=n_top_genes, theta=theta, seed=pca_seed)
    smoothed = smooth_embedding(pcs, grid_adjacency(array_row, array_col), rings=rings)
    return bone, smoothed, pcs, usable


def mean_pairwise_ari(label_sets) -> float:
    # Mean adjusted Rand index over all pairs of labelings
    pairs = list(combinations(label_sets, 2))
    return float(np.mean([adjusted_rand_score(a, b) for a, b in pairs]))