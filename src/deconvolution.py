"""Deconvolution of 56-um bins into cell-type-like components (Step 10).

Two routes:

1. Reference-free (always runs): a topic model (latent Dirichlet allocation) on
   counts, as in STdeconvolve (Miller et al., Nat Commun 2022). Each bin is a
   mixture of K topics; each topic is a distribution over genes. K is chosen by
   held-out likelihood: topic proportions are fitted on the training half of the
   count split and the likelihood is scored on the independent test half.
   Topics are then named by the curated gene programs they enrich.

2. Reference-based (runs when a single-cell reference is supplied): per-cell-type
   expression signatures from the reference, and non-negative least squares of
   each bin's (lightly smoothed) expression profile on those signatures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment, nnls
from sklearn.decomposition import LatentDirichletAllocation


def heldout_loglik(theta, beta, test_coo) -> float:
    """Mean log-likelihood per held-out count: sum x log(theta beta) / sum x."""
    p = np.einsum("ik,ki->i", theta[test_coo.row], beta[:, test_coo.col])
    return float((test_coo.data * np.log(np.maximum(p, 1e-300))).sum() / test_coo.data.sum())


def fit_lda(train, k, seed=0, max_iter=25):
    lda = LatentDirichletAllocation(n_components=k, learning_method="batch", max_iter=max_iter,
                                    random_state=seed, n_jobs=-1).fit(train)
    theta = lda.transform(train)
    theta /= theta.sum(axis=1, keepdims=True)
    beta = lda.components_ / lda.components_.sum(axis=1, keepdims=True)
    return lda, theta, beta


def choose_k(train, test, ks=(2, 4, 6, 8, 10), seed=0, max_iter=25):
    """Fit LDA for each K on `train`; score held-out likelihood on `test` (same bins).

    Returns (table, fits). The baseline K = 1 (one gene distribution for all bins)
    is included, so the gain from mixing topics is visible.
    """
    train = sparse.csr_matrix(train)
    test_coo = sparse.coo_matrix(test)
    g = np.asarray(train.sum(axis=0)).ravel() + 0.5
    rows = [{"K": 1, "heldout_loglik_per_count": heldout_loglik(np.ones((train.shape[0], 1)),
                                                                (g / g.sum())[None, :], test_coo)}]
    fits = {}
    for k in ks:
        lda, theta, beta = fit_lda(train, k, seed=seed, max_iter=max_iter)
        fits[k] = (lda, theta, beta)
        rows.append({"K": k, "heldout_loglik_per_count": heldout_loglik(theta, beta, test_coo)})
    return pd.DataFrame(rows), fits


def match_topics(beta_a, beta_b) -> tuple[np.ndarray, np.ndarray]:
    """Match topics of two fits by correlation of log gene distributions (Hungarian).

    Returns (order of b matched to a, correlation of each matched pair).
    """
    la, lb = np.log(beta_a + 1e-9), np.log(beta_b + 1e-9)
    la = (la - la.mean(1, keepdims=True)) / la.std(1, keepdims=True)
    lb = (lb - lb.mean(1, keepdims=True)) / lb.std(1, keepdims=True)
    corr = la @ lb.T / la.shape[1]
    r, c = linear_sum_assignment(-corr)
    return c[np.argsort(r)], corr[r, c][np.argsort(r)]


def topic_program_scores(beta, gene_names, programs: dict) -> pd.DataFrame:
    """log2 enrichment of each program's gene mass in each topic vs the mean topic.

    Rows: topics; columns: programs. Programs with fewer than two genes among the
    modelled genes are left out.
    """
    idx = pd.Index(gene_names)
    out = {}
    for name, genes in programs.items():
        present = [g for g in genes if g in idx]
        if len(present) < 2:
            continue
        mass = beta[:, idx.get_indexer(present)].sum(axis=1)
        out[name] = np.log2((mass + 1e-9) / (mass.mean() + 1e-9))
    return pd.DataFrame(out, index=[f"topic_{k}" for k in range(beta.shape[0])])


def top_genes(beta, gene_names, n=8) -> list[str]:
    """Top genes per topic by lift (topic share relative to the mean topic)."""
    lift = np.log((beta + 1e-9) / (beta.mean(axis=0, keepdims=True) + 1e-9)) * (beta > np.median(beta))
    names = np.asarray(gene_names)
    return [";".join(names[np.argsort(row)[::-1][:n]]) for row in lift]


# Reference-based route
def reference_signatures(ref_counts, cell_types, gene_names_ref, genes, min_cells: int = 20) -> pd.DataFrame:
    """Mean expression profile per cell type (each cell normalised to sum 1), on `genes`."""
    ref_counts = sparse.csr_matrix(ref_counts, dtype=np.float64)
    idx = pd.Index(gene_names_ref).get_indexer(genes)
    keep = idx >= 0
    x = ref_counts[:, idx[keep]]
    x = sparse.diags(1.0 / np.maximum(np.asarray(x.sum(axis=1)).ravel(), 1)) @ x
    sig = {}
    for ct in pd.unique(cell_types):
        m = np.asarray(cell_types) == ct
        if m.sum() >= min_cells:
            sig[ct] = np.asarray(x[m].mean(axis=0)).ravel()
    return pd.DataFrame(sig, index=np.asarray(genes)[keep]).T


def nnls_deconvolve(counts, signatures: pd.DataFrame) -> np.ndarray:
    """Cell-type proportions per bin by NNLS of the bin's gene frequencies on the signatures."""
    counts = sparse.csr_matrix(counts, dtype=np.float64)
    tot = np.maximum(np.asarray(counts.sum(axis=1)).ravel(), 1)
    freq = (sparse.diags(1.0 / tot) @ counts).toarray()
    S = signatures.to_numpy().T
    w = np.vstack([nnls(S, f)[0] for f in freq])
    s = w.sum(axis=1, keepdims=True)
    return np.divide(w, s, out=np.zeros_like(w), where=s > 0)
