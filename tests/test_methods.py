"""Unit tests for src/ on small synthetic data (run: pytest -q)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import deconvolution as dc  # noqa: E402
import section_pipeline as sp  # noqa: E402
import visium_methods as vm  # noqa: E402


def grid(n=30):
    r, c = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return r.ravel(), c.ravel()


# Count splitting ---------------------------------------------------------------
def test_split_counts_adds_up_for_both_methods():
    rng = np.random.default_rng(0)
    x = sparse.csr_matrix(rng.poisson(2.0, (200, 50)).astype(float))
    for method in ("poisson", "nb"):
        a, b = vm.split_counts(x, seed=1, method=method)
        assert (a + b - x).count_nonzero() == 0
        assert a.min() >= 0 and b.min() >= 0


def test_estimate_nb_size_recovers_dispersion():
    rng = np.random.default_rng(0)
    mu = rng.gamma(2, 1, (3000, 1)) * rng.gamma(1, 1, (1, 100))
    x = rng.negative_binomial(2.0, 2.0 / (2.0 + mu))
    size = vm.estimate_nb_size(sparse.csr_matrix(x.astype(float)))
    assert 1.5 < np.median(size) < 2.7


def test_nb_thinning_gives_independent_halves_where_poisson_does_not():
    rng = np.random.default_rng(0)
    mu = rng.gamma(2, 1, (3000, 1)) * rng.gamma(1, 1, (1, 100))
    x = sparse.csr_matrix(rng.negative_binomial(2.0, 2.0 / (2.0 + mu)).astype(float))

    def mean_corr(method):
        a, b = vm.split_counts(x, seed=3, method=method)
        a, b = a.toarray(), b.toarray()
        return np.nanmean([np.corrcoef(a[:, j] - mu[:, j] / 2, b[:, j] - mu[:, j] / 2)[0, 1] for j in range(100)])

    assert mean_corr("poisson") > 0.15
    assert abs(mean_corr("nb")) < 0.05


# Geometry ----------------------------------------------------------------------
def test_grid_adjacency_degrees_and_groups():
    r, c = grid(5)
    a = vm.grid_adjacency(r, c)
    deg = np.asarray(a.sum(axis=1)).ravel().reshape(5, 5)
    assert deg[2, 2] == 4 and deg[0, 0] == 2 and deg[0, 2] == 3
    groups = (c >= 2)
    ag = vm.grid_adjacency(r, c, groups=groups)
    i, j = ag.nonzero()
    assert np.all(groups[i] == groups[j])


def test_fit_grid_basis_and_area_fraction_on_rotated_grid():
    r, c = grid(10)
    theta = np.deg2rad(5)
    a = 20 * np.array([np.sin(theta), np.cos(theta)])   # one row step in (x, y)
    b = 20 * np.array([np.cos(theta), -np.sin(theta)])  # one column step
    xy = np.array([100, 100]) + np.outer(r, a) + np.outer(c, b)
    _, a_hat, b_hat, rms = vm.fit_grid_basis(r, c, xy)
    assert rms < 1e-6 and np.allclose(a_hat, a) and np.allclose(b_hat, b)
    full = np.ones((400, 400), dtype=bool)
    assert np.allclose(vm.bin_area_fraction(full, r, c, xy), 1)
    left = np.zeros((400, 400), dtype=bool)
    left[:, :200] = True
    frac = vm.bin_area_fraction(left, r, c, xy)
    assert frac.min() == 0 and frac.max() == 1


def test_failed_capture_flags_dead_region_not_shallow_tissue():
    r, c = grid(32)
    bone = (c < 16)
    tot = np.where(bone, 30.0, 300.0)            # bone is shallow by biology
    dead = (r >= 24)
    tot[dead] = 3.0                               # capture failed in a band
    flagged = vm.failed_capture_blocks(tot, bone, r, c, block=8)
    assert flagged[dead].all()
    assert not flagged[~dead].any()


# Marker test -------------------------------------------------------------------
def make_domains(seed=0, n=72, effect=4.0):
    rng = np.random.default_rng(seed)
    r, c = grid(n)
    labels = np.where(c < n // 3, "bone", np.where((r // 5 + c // 5) % 2 == 0, "marrow_0", "marrow_1")).astype(object)
    depth = np.where(labels == "bone", 20, 200)
    p = rng.dirichlet(np.ones(300))
    lam = np.outer(depth, p)
    lam[labels == "marrow_0", 0] *= effect        # gene 0 marks marrow_0
    return sparse.csr_matrix(rng.poisson(lam).astype(float)), labels, r, c


def test_contrast_reference_rules():
    labels = np.array(["bone", "marrow_0", "marrow_1", "marrow_0"])
    assert vm.contrast_reference(labels, "bone").tolist() == [False, True, True, True]
    assert vm.contrast_reference(labels, "marrow_0").tolist() == [False, False, True, False]


def test_block_test_finds_true_marker_and_is_calibrated():
    x, labels, r, c = make_domains()
    blocks = vm.spatial_blocks(r, c, 8)
    res = vm.paired_block_pseudobulk(x, labels, blocks, "marrow_0", reference=vm.contrast_reference(labels, "marrow_0"),
                                     gene_names=np.array([f"g{i}" for i in range(300)]))
    top = res.set_index("gene").loc["g0"]
    assert top["padj"] < 1e-3 and top["log2fc_pooled"] > 1.5
    rng = np.random.default_rng(1)
    rates = []
    for _ in range(5):
        fake = np.where(labels == "bone", "bone", "other").astype(object)
        fake[rng.choice(np.flatnonzero(labels != "bone"), 300, replace=False)] = "fake"
        null = vm.paired_block_pseudobulk(x, fake, blocks, "fake", reference=vm.contrast_reference(fake, "fake"))
        rates.append((null["pval"] < 0.05).mean())
    assert 0.0 < np.mean(rates) < 0.10


def test_block_test_reports_untestable_domain():
    x, labels, r, c = make_domains()
    labels = labels.copy()
    labels[:2] = "tiny"
    res = vm.paired_block_pseudobulk(x, labels, vm.spatial_blocks(r, c, 8), "tiny")
    assert res.empty and "blocks" in res.attrs["reason"]


def test_program_counts_sums_genes():
    x = sparse.csr_matrix(np.array([[1, 2, 3], [0, 5, 1]], dtype=float))
    p, names, used = vm.program_counts(x, ["A", "B", "C"], {"AB": ["A", "B", "Z"], "single": ["C"]})
    assert names == ["AB"] and used["AB"] == ["A", "B"]
    assert p.toarray().ravel().tolist() == [3, 5]


# Stability and consensus -------------------------------------------------------
def test_domain_jaccard_and_classes():
    a = np.array(["x"] * 50 + ["y"] * 50)
    b = np.array(["p"] * 45 + ["q"] * 55)
    j = vm.domain_jaccard(a, b)
    assert j["x"] == pytest.approx(0.9) and j["y"] == pytest.approx(50 / 55)
    assert vm.stability_class(0.8) == "stable" and vm.stability_class(0.3) == "unstable"


def test_consensus_recovers_clear_clusters():
    rng = np.random.default_rng(0)
    truth = np.r_[np.zeros(60, int), np.ones(40, int)]
    runs = []
    for _ in range(10):
        lab = truth.copy()
        flip = rng.random(100) < 0.1
        lab[flip] = 1 - lab[flip]
        runs.append(lab)
    lab, certainty = vm.consensus_labels(runs, k=2)
    assert (lab == truth).mean() > 0.95 or (lab != truth).mean() > 0.95
    assert certainty.mean() > 0.7


# Deconvolution -----------------------------------------------------------------
def test_nnls_recovers_mixture_proportions():
    rng = np.random.default_rng(0)
    sig = pd.DataFrame(rng.dirichlet(np.ones(200) * 0.3, 3), index=["A", "B", "C"])
    w = rng.dirichlet(np.ones(3), 50)
    x = sparse.csr_matrix(rng.poisson(5000 * w @ sig.to_numpy()).astype(float))
    est = dc.nnls_deconvolve(x, sig)
    assert np.abs(est - w).mean() < 0.03


def test_heldout_likelihood_prefers_true_topic_number():
    rng = np.random.default_rng(0)
    beta = rng.dirichlet(np.ones(150) * 0.2, 3)
    theta = rng.dirichlet(np.ones(3) * 0.3, 600)
    lam = 100 * theta @ beta
    train = sparse.csr_matrix(rng.poisson(lam).astype(float))
    test = sparse.csr_matrix(rng.poisson(lam).astype(float))
    table, _ = dc.choose_k(train, test, ks=(2, 3, 6), max_iter=30)
    ll = table.set_index("K")["heldout_loglik_per_count"]
    assert ll[3] > ll[1] and ll[3] > ll[2]


# Replication matching ----------------------------------------------------------
def test_match_domains_lone_marrow_domain_is_matched():
    genes = [f"g{i}" for i in range(20)]
    rng = np.random.default_rng(0)
    ref = pd.DataFrame(rng.normal(size=(3, 20)), index=["bone", "marrow_0", "marrow_1"], columns=genes)
    query = ref.loc[["bone", "marrow_0"]] + rng.normal(0, 0.2, (2, 20))
    m, _ = sp.match_domains(ref, query)
    m = m.set_index("reference_domain")
    assert m.loc["marrow_0", "best_query_domain"] == "marrow_0"
    assert m.loc["marrow_0", "replicated"]
    assert m.loc["bone", "replicated"]


def test_match_domains_finds_permuted_marrow_domains():
    genes = [f"g{i}" for i in range(40)]
    rng = np.random.default_rng(0)
    ref = pd.DataFrame(rng.normal(size=(4, 40)), index=["bone", "marrow_0", "marrow_1", "marrow_2"], columns=genes)
    query = ref.rename(index={"marrow_0": "marrow_2", "marrow_2": "marrow_0"}) + rng.normal(0, 0.2, (4, 40))
    m, _ = sp.match_domains(ref, query)
    m = m.set_index("reference_domain")
    assert m.loc["marrow_0", "best_query_domain"] == "marrow_2"
    assert m["replicated"].all()
