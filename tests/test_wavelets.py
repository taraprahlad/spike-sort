"""Haar + KS checks (CLAUDE.md: Haar inverts exactly; hand-computed 8-sample example matches).
Work the 8-sample example by hand BEFORE reading the expected numbers below."""

import numpy as np
import pytest

from spikesort import features as fe
from spikesort import recording as rec
from spikesort import sorter as so
from spikesort import wavelets as wv

FS = 24000.0


# ---------- haar_step ----------

def test_haar_step_pairs():
    a, d = wv.haar_step(np.array([4.0, 2.0, 5.0, 5.0]))
    assert list(a) == [3.0, 5.0]
    assert list(d) == [1.0, 0.0]


def test_haar_step_works_row_by_row():
    X = np.array([[4.0, 2.0], [1.0, 3.0]])
    a, d = wv.haar_step(X)
    assert a.shape == (2, 1)
    assert np.allclose(a[:, 0], [3.0, 2.0])
    assert np.allclose(d[:, 0], [1.0, -1.0])


# ---------- multilevel ----------

def test_haar_hand_example_8_samples():
    x = np.array([4.0, 2.0, 5.0, 5.0, 1.0, 3.0, 0.0, 2.0])
    c = wv.haar(x, levels=3)
    # level 1: a=[3,5,2,1] d=[1,0,-1,-1]; level 2: a=[4,1.5] d=[-1,0.5]; level 3: a=[2.75] d=[1.25]
    assert np.allclose(c, [2.75, 1.25, -1.0, 0.5, 1.0, 0.0, -1.0, -1.0])


def test_haar_first_coefficient_is_the_mean():
    x = np.random.default_rng(0).normal(size=64)
    assert wv.haar(x, levels=6)[0] == pytest.approx(x.mean())


def test_haar_inverts_exactly():
    X = np.random.default_rng(1).normal(size=(50, 64))
    assert np.allclose(wv.inverse_haar(wv.haar(X, 4), 4), X, atol=1e-12)


def test_haar_keeps_length():
    assert wv.haar(np.zeros((3, 64)), 4).shape == (3, 64)


# ---------- KS ----------

def test_ks_small_for_normal_data():
    v = np.random.default_rng(2).normal(5.0, 3.0, 5000)
    assert wv.ks_stat(v) < 0.02


def test_ks_large_for_bimodal_data():
    rng = np.random.default_rng(3)
    v = np.concatenate([rng.normal(-3, 1, 2500), rng.normal(3, 1, 2500)])
    assert wv.ks_stat(v) > 0.1


def test_ks_ignores_shift_and_scale():
    v = np.random.default_rng(4).exponential(size=1000)
    assert wv.ks_stat(10 * v - 7) == pytest.approx(wv.ks_stat(v))


def test_ks_hand_example():
    # z of [-1, 1] is [-1, 1]; Phi(-1)=0.1587, Phi(1)=0.8413
    # gaps: after -1: 0.5-0.1587, before -1: 0.1587, after 1: 1-0.8413, before 1: 0.8413-0.5
    assert wv.ks_stat(np.array([-1.0, 1.0])) == pytest.approx(0.8413447 - 0.5)


def test_ks_constant_is_zero():
    assert wv.ks_stat(np.ones(10)) == 0.0


def test_select_picks_the_bimodal_columns():
    rng = np.random.default_rng(5)
    C = rng.normal(size=(1000, 6))
    C[:, 4] += np.where(rng.random(1000) < 0.5, -4, 4)   # strongly bimodal
    C[:, 1] += np.where(rng.random(1000) < 0.5, -2, 2)   # mildly bimodal
    assert list(wv.select_coefficients(C, 2)) == [4, 1]


# ---------- end to end ----------

def test_wavelets_sort_two_different_neurons():
    trace, key = rec.simulate_recording([40.0, 80.0], [15.0, 15.0], 10.0, 0.05, seed=5)
    x = so.bandpass(trace, FS)
    d = so.detect(x, FS)
    spikes, kept = fe.cut_spikes(x, d)
    d = d[kept]
    F, _ = wv.wavelet_features(spikes, n_coeffs=3)
    best = fe.best_gmm(F, np.random.default_rng(0), k_max=4)
    match = so.match_spikes(d, key["samples"], FS)
    hit = match >= 0
    assert fe.assignment_accuracy(best["labels"][match[hit]], key["neuron_ids"][hit]) > 0.9
