"""Tier 1 sorter checks: filter, robust sigma, negative-only detection, scoring."""

import numpy as np
import pytest

from spikesort import recording as rec
from spikesort import sorter as so

FS = 24000.0


# ---------- bandpass ----------

def sine(freq, n=24000):
    return np.sin(2 * np.pi * freq * np.arange(n) / FS)


def test_bandpass_keeps_in_band_sine():
    y = so.bandpass(sine(1000.0), FS)
    assert np.std(y[2000:-2000]) == pytest.approx(np.std(sine(1000.0)), rel=0.02)


def test_bandpass_removes_dc_and_slow_and_fast():
    for x in [np.ones(24000), sine(20.0), sine(11000.0)]:
        assert np.std(so.bandpass(x, FS)[2000:-2000]) < 0.05


def test_bandpass_is_zero_phase():
    # zero-phase: the filtered sine lines up with the original (no time shift)
    x = sine(1000.0)
    y = so.bandpass(x, FS)
    assert np.corrcoef(x[2000:-2000], y[2000:-2000])[0, 1] > 0.99


# ---------- robust sigma ----------

def test_robust_sigma_recovers_true_sigma_on_noise():
    x = np.random.default_rng(0).normal(0, 3.0, 200000)
    assert so.robust_sigma(x) == pytest.approx(3.0, rel=0.02)


def test_robust_sigma_ignores_spikes_but_std_does_not():
    # CLAUDE.md check: robust sigma stays accurate as firing rises, plain std overestimates
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1.0, 240000)
    spikes = rng.choice(len(x) - 10, 2000, replace=False)
    for s in spikes:
        x[s:s + 5] -= 20.0
    assert so.robust_sigma(x) == pytest.approx(1.0, rel=0.1)
    assert np.std(x) > 1.5


# ---------- detection ----------

def pulses(n, troughs, depth=-10.0, noise=0.5, seed=2):
    """small noise plus triangular negative dips whose minimum is exactly at each trough."""
    x = np.random.default_rng(seed).normal(0, noise, n)
    for t in troughs:
        x[t - 3:t + 4] += depth * np.array([0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25])
    return x


def test_detect_finds_troughs_exactly():
    troughs = [1000, 5000, 9000, 15000]
    d = so.detect(pulses(20000, troughs), FS)
    assert list(d) == troughs


def test_detect_returns_sorted_ints():
    d = so.detect(pulses(20000, [3000, 12000]), FS)
    assert np.issubdtype(np.asarray(d).dtype, np.integer)
    assert np.all(np.diff(d) > 0)


def test_detect_ignores_positive_peaks():
    x = pulses(20000, [4000]) - pulses(20000, [10000], noise=0.0)   # +10 bump at 10000
    assert list(so.detect(x, FS)) == [4000]


def test_detect_dead_time_merges_close_dips():
    # two dips 10 samples apart (0.4 ms) with 1 ms dead time -> one detection
    d = so.detect(pulses(20000, [5000, 5010]), FS)
    assert len(d) == 1


def test_detect_white_noise_rate_matches_one_sided_tail():
    # CLAUDE.md: on white noise, detections per sample ~ 1 - Phi(4) = 3.17e-5
    x = np.random.default_rng(3).normal(0, 1.0, 10_000_000)
    d = so.detect(x, FS)
    assert len(d) / len(x) == pytest.approx(3.17e-5, rel=0.2)


# ---------- scoring ----------

def test_match_hand_example():
    # window 0.5 ms = 12 samples
    m = so.match_spikes(np.array([10, 50, 100]), np.array([12, 70, 101]), FS)
    assert list(m) == [0, -1, 2]


def test_match_each_detection_used_once():
    m = so.match_spikes(np.array([11]), np.array([10, 12]), FS)
    assert sorted(m) == [-1, 0]


def test_match_empty_inputs():
    assert len(so.match_spikes(np.array([], dtype=int), np.array([5, 9]), FS)) == 2
    assert np.all(so.match_spikes(np.array([], dtype=int), np.array([5, 9]), FS) == -1)


# ---------- end to end on a simulated recording ----------

def test_detects_one_close_neuron_in_noise():
    trace, key = rec.simulate_recording([50.0], [20.0], 10.0, 0.1, seed=4)
    d = so.detect(so.bandpass(trace, FS), FS)
    s = so.detection_scores(d, key["samples"], FS)
    assert s["detection_rate"] > 0.95
    # background spikes from neurons just past 150 um sometimes cross 4 sigma: ~1-2 per second
    assert s["false_positives"] / 10.0 < 3.0
