"""Tier 2 checks: alignment, PCA, EM (CLAUDE.md: EM recovers a known mixture with
rising log-likelihood; BIC picks the right K; two different neurons sort well)."""

import numpy as np
import pytest

from spikesort import features as fe
from spikesort import recording as rec
from spikesort import sorter as so

FS = 24000.0


# ---------- cut_spikes ----------

def test_cut_spikes_shape_and_alignment():
    x = np.arange(1000, dtype=float)
    spikes, kept = fe.cut_spikes(x, np.array([100, 500]), pre=20, post=44)
    assert spikes.shape == (2, 64)
    assert np.all(spikes[:, 20] == [100, 500])      # trough at column PRE
    assert spikes[0, 0] == 80 and spikes[0, -1] == 143


def test_cut_spikes_drops_edges():
    x = np.zeros(1000)
    spikes, kept = fe.cut_spikes(x, np.array([5, 500, 990]), pre=20, post=44)
    assert list(kept) == [False, True, False]
    assert spikes.shape == (1, 64)


# ---------- PCA ----------

def two_blobs(n=300, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, (n, 10))
    b = rng.normal(0, 1, (n, 10))
    b[:, :] += 8.0                     # second blob shifted along the all-ones direction
    return np.vstack([a, b])


def test_pca_shape_and_centered():
    f = fe.pca(two_blobs(), 3)
    assert f.shape == (600, 3)
    assert np.allclose(f.mean(axis=0), 0, atol=1e-9)


def test_pca_first_component_has_most_variance():
    f = fe.pca(two_blobs(), 3)
    v = f.var(axis=0)
    assert v[0] > v[1] >= v[2]
    # the blob separation (8 per dimension, 10 dims) dominates PC1
    assert v[0] > 100


# ---------- EM ----------

def mixture(seed=1, n=600):
    rng = np.random.default_rng(seed)
    means = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]])
    weights = np.array([0.5, 0.3, 0.2])
    z = rng.choice(3, n, p=weights)
    X = means[z] + rng.normal(0, 1.0, (n, 2))
    return X, z, means, weights


def test_e_step_rows_sum_to_one():
    X, _, means, weights = mixture()
    covs = np.array([np.eye(2)] * 3)
    R, ll = fe.e_step(X, weights, means, covs)
    assert R.shape == (len(X), 3)
    assert np.allclose(R.sum(axis=1), 1.0)
    assert np.isfinite(ll)


def test_e_step_one_cluster_loglik_is_sum_of_logpdf():
    X, _, _, _ = mixture()
    R, ll = fe.e_step(X, np.array([1.0]), np.array([[1.0, 1.0]]), np.array([np.eye(2)]))
    assert np.allclose(R, 1.0)
    assert ll == pytest.approx(np.sum(fe.gaussian_logpdf(X, np.array([1.0, 1.0]), np.eye(2))))


def test_e_step_handles_far_points_without_nan():
    # far-away points underflow exp() unless you subtract the row max first
    X = np.array([[1000.0, 1000.0]])
    R, ll = fe.e_step(X, np.array([0.5, 0.5]), np.array([[0.0, 0.0], [1.0, 1.0]]),
                      np.array([np.eye(2)] * 2))
    assert np.all(np.isfinite(R)) and np.isfinite(ll)
    assert R[0, 1] == pytest.approx(1.0)


def test_m_step_with_hard_assignments_gives_sample_stats():
    X, z, _, _ = mixture()
    R = np.eye(3)[z]
    w, m, c = fe.m_step(X, R, reg=0.0)
    for k in range(3):
        assert m[k] == pytest.approx(X[z == k].mean(axis=0))
        assert c[k] == pytest.approx(np.cov(X[z == k].T, bias=True))
        assert w[k] == pytest.approx(np.mean(z == k))


def test_em_recovers_known_mixture_and_loglik_never_drops():
    X, z, means, weights = mixture()
    fit = fe.fit_gmm(X, 3, np.random.default_rng(2))
    assert np.all(np.diff(fit["loglik"]) >= -1e-8)
    order = np.argsort(fit["means"][:, 0] + 10 * fit["means"][:, 1])
    true_order = np.argsort(means[:, 0] + 10 * means[:, 1])
    assert np.allclose(fit["means"][order], means[true_order], atol=0.3)
    assert np.allclose(fit["weights"][order], weights[true_order], atol=0.05)


def test_bic_picks_three_clusters():
    X, _, _, _ = mixture()
    best = fe.best_gmm(X, np.random.default_rng(3), k_max=5)
    assert len(best["weights"]) == 3


# ---------- end to end ----------

def test_two_different_neurons_sort_well():
    trace, key = rec.simulate_recording([40.0, 80.0], [15.0, 15.0], 10.0, 0.05, seed=5)
    x = so.bandpass(trace, FS)
    d = so.detect(x, FS)
    spikes, kept = fe.cut_spikes(x, d)
    d = d[kept]
    f = fe.pca(spikes, 3)
    best = fe.best_gmm(f, np.random.default_rng(0), k_max=4)
    match = so.match_spikes(d, key["samples"], FS)
    hit = match >= 0
    labels = best["labels"][match[hit]]
    true_ids = key["neuron_ids"][hit]
    assert fe.assignment_accuracy(labels, true_ids) > 0.9


# ---------- refractory violations ----------

def test_refractory_hand_example():
    # 24 samples = 1 ms at 24 kHz. ISIs: 24 (1 ms, violation), 100, 48 (exactly 2 ms, not a violation)
    s = np.array([0, 24, 124, 172])
    assert fe.refractory_violations(s, FS) == pytest.approx(1 / 3)


def test_refractory_unsorted_input_and_tiny_clusters():
    assert fe.refractory_violations(np.array([172, 0, 124, 24]), FS) == pytest.approx(1 / 3)
    assert fe.refractory_violations(np.array([5]), FS) == 0.0
    assert fe.refractory_violations(np.array([], dtype=int), FS) == 0.0


def test_refractory_clean_unit_zero_merged_unit_not():
    rng = np.random.default_rng(7)
    a = np.round(rec.spike_train(15.0, 200.0, rng) * FS).astype(int)
    b = np.round(rec.spike_train(15.0, 200.0, rng) * FS).astype(int)
    assert fe.refractory_violations(a, FS) == 0.0
    merged = fe.refractory_violations(np.concatenate([a, b]), FS)
    assert 0.01 < merged < 0.05        # lesson estimate: ~15 Hz * 2 ms = 3%
