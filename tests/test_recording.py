"""Checks for spike trains and the full recording (ROADMAP Nov 11 row).

- mean rate matches the requested rate after the refractory correction
- no inter-spike interval under 2 ms; ISIs beyond the dead time are exponential
- overlapping spikes add; spikes at the edges are cut off, not dropped or crashing
- background neurons are uniform in volume; background std levels off as r_max grows (1/r^2)
- the answer key matches where waveforms were placed
- a fixed seed reproduces the recording exactly
"""

import numpy as np
import pytest

from spikesort import extracellular as ex
from spikesort import recording as rec


# ---------- corrected_rate ----------

def test_corrected_rate_worked_example():
    # lesson example: ask for 20 Hz with 2 ms dead time -> lam = 20 / 0.96
    assert rec.corrected_rate(20.0, 0.002) == pytest.approx(20.0 / 0.96)


def test_corrected_rate_round_trip():
    # plugging lam back into mean rate = 1 / (refractory + 1/lam) gives the request back
    for rate in [1.0, 10.0, 50.0, 200.0]:
        lam = rec.corrected_rate(rate, 0.002)
        assert 1.0 / (0.002 + 1.0 / lam) == pytest.approx(rate)


def test_corrected_rate_no_refractory_changes_nothing():
    assert rec.corrected_rate(30.0, 0.0) == pytest.approx(30.0)


def test_corrected_rate_impossible_rate_raises():
    with pytest.raises(ValueError):
        rec.corrected_rate(500.0, 0.002)   # one spike every 2 ms is the ceiling


# ---------- spike_train ----------

def test_spike_train_sorted_and_in_range():
    t = rec.spike_train(20.0, 10.0, np.random.default_rng(0))
    assert np.all(np.diff(t) > 0)
    assert t.min() >= 0.0 and t.max() < 10.0


def test_spike_train_no_isi_below_refractory():
    t = rec.spike_train(100.0, 50.0, np.random.default_rng(1))
    assert np.diff(t).min() >= 0.002


@pytest.mark.parametrize("rate", [5.0, 20.0, 100.0])
def test_spike_train_mean_rate_matches_request(rate):
    duration = 10000.0 / rate          # ~10,000 spikes, so counting noise is ~1%
    t = rec.spike_train(rate, duration, np.random.default_rng(2))
    assert len(t) / duration == pytest.approx(rate, rel=0.03)


def test_spike_train_isi_is_shifted_exponential():
    # ISI - refractory should be exponential: its mean and std are both 1/lam
    rate = 50.0
    isi = np.diff(rec.spike_train(rate, 200.0, np.random.default_rng(3)))
    extra = isi - 0.002
    lam = rec.corrected_rate(rate)
    assert extra.mean() == pytest.approx(1.0 / lam, rel=0.05)
    assert extra.std() == pytest.approx(1.0 / lam, rel=0.05)


def test_spike_train_reproducible_with_seed():
    a = rec.spike_train(20.0, 10.0, np.random.default_rng(42))
    b = rec.spike_train(20.0, 10.0, np.random.default_rng(42))
    c = rec.spike_train(20.0, 10.0, np.random.default_rng(43))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_spike_train_long_duration_not_cut_short():
    # catches drawing too few intervals: spikes must reach close to the end
    t = rec.spike_train(20.0, 100.0, np.random.default_rng(4))
    assert t.max() > 99.0


# ---------- make_template (plumbing, already written) ----------

def test_template_trough_is_minus_one():
    template, k = rec.make_template()
    assert template[k] == pytest.approx(-1.0)
    assert template.min() == pytest.approx(-1.0)
    assert len(template) == int(round(rec.TEMPLATE_MS * rec.FS / 1000))


# ---------- place_waveforms ----------

TOY = np.array([0.2, -1.0, 0.5])   # lesson picture: trough at index 1


def test_place_single_spike_matches_lesson_picture():
    trace = rec.place_waveforms(12, TOY, 1, np.array([3]), np.array([1.0]))
    expected = np.zeros(12)
    expected[2:5] = [0.2, -1.0, 0.5]
    assert np.allclose(trace, expected)


def test_place_overlapping_spikes_add():
    # lesson picture: A at 3, B at 4
    trace = rec.place_waveforms(12, TOY, 1, np.array([3, 4]), np.array([1.0, 1.0]))
    expected = np.zeros(12)
    expected[2:6] = [0.2, -0.8, -0.5, 0.5]
    assert np.allclose(trace, expected)


def test_place_two_spikes_on_same_sample_add():
    # catches trace[idx] += x, which adds only once when idx has repeats
    trace = rec.place_waveforms(12, TOY, 1, np.array([5, 5]), np.array([1.0, 2.0]))
    assert trace[5] == pytest.approx(-3.0)


def test_place_uses_amplitudes():
    trace = rec.place_waveforms(12, TOY, 1, np.array([3, 8]), np.array([10.0, 25.0]))
    assert trace[3] == pytest.approx(-10.0)
    assert trace[8] == pytest.approx(-25.0)
    assert trace[9] == pytest.approx(12.5)


def test_place_spikes_at_edges_are_cut_off():
    trace = rec.place_waveforms(6, TOY, 1, np.array([0, 5]), np.array([1.0, 1.0]))
    # spike at 0: its 0.2 would land at -1 (cut off); spike at 5: its 0.5 would land at 6 (cut off)
    assert np.allclose(trace, [-1.0, 0.5, 0.0, 0.0, 0.2, -1.0])


def test_place_no_spikes_gives_zeros():
    trace = rec.place_waveforms(10, TOY, 1, np.array([], dtype=int), np.array([]))
    assert np.array_equal(trace, np.zeros(10))


# ---------- background_radii ----------

def test_radii_in_range():
    r = rec.background_radii(10000, 100.0, 400.0, np.random.default_rng(5))
    assert r.min() >= 100.0 and r.max() <= 400.0


def test_radii_uniform_in_volume():
    # fraction inside r_mid should equal the volume fraction, not the length fraction
    r_min, r_max, r_mid = 100.0, 400.0, 250.0
    r = rec.background_radii(100000, r_min, r_max, np.random.default_rng(6))
    volume_fraction = (r_mid**3 - r_min**3) / (r_max**3 - r_min**3)   # about 0.24, not 0.5
    assert np.mean(r < r_mid) == pytest.approx(volume_fraction, abs=0.01)


# ---------- background ----------

def test_background_power_levels_off_as_r_max_grows():
    # 1/r^2: power ~ 1/r_min - 1/r_max, so going 400 -> 800 adds only ~17%, and 800 -> 1600 ~7%.
    # (under 1/r every doubling would keep adding: power ~ r_max - r_min)
    # averaged over seeds because the few nearest neurons dominate.
    def mean_power(r_max):
        return np.mean([rec.background(1.0, np.random.default_rng(s), density=2e-5,
                                       r_min=100.0, r_max=r_max).var()
                        for s in range(4)])
    p200, p400, p800 = mean_power(200.0), mean_power(400.0), mean_power(800.0)
    predicted = lambda r_max: 1 / 100.0 - 1 / r_max
    assert p400 / p200 == pytest.approx(predicted(400) / predicted(200), rel=0.15)   # 1.5
    assert p800 / p400 == pytest.approx(predicted(800) / predicted(400), rel=0.15)   # 1.17


# ---------- simulate_recording ----------

def test_answer_key_matches_placed_troughs():
    # one unit, no noise: the trace at every key sample is the unit's trough
    trace, key = rec.simulate_recording([50.0], [20.0], 10.0, 0.0, seed=7)
    assert len(key["samples"]) > 150
    assert np.all(key["neuron_ids"] == 0)
    assert np.allclose(trace[key["samples"]], -rec.A_REF, rtol=0.02)


def test_answer_key_ids_and_amplitudes_two_units():
    trace, key = rec.simulate_recording([50.0, 100.0], [10.0, 10.0], 10.0, 0.0, seed=8)
    s, ids = key["samples"], key["neuron_ids"]
    assert np.all(np.diff(s) >= 0)                       # sorted by time
    assert set(np.unique(ids)) == {0, 1}
    far = s[ids == 1]
    # isolated far-unit spikes (no near spike within 4 ms) sit at 100 * (50/100)^2 = 25 uV
    near = s[ids == 0]
    isolated = [x for x in far if np.min(np.abs(near - x)) > 0.004 * rec.FS]
    assert np.allclose(trace[isolated], -25.0, rtol=0.02)


def test_noise_level_sets_background_std():
    trace, key = rec.simulate_recording([], [], 5.0, 0.1, seed=9)
    assert len(key["samples"]) == 0
    assert trace.std() == pytest.approx(0.1 * rec.A_REF)


def test_recording_reproducible_with_seed():
    a, ka = rec.simulate_recording([60.0, 90.0], [15.0, 25.0], 5.0, 0.1, seed=11)
    b, kb = rec.simulate_recording([60.0, 90.0], [15.0, 25.0], 5.0, 0.1, seed=11)
    c, _ = rec.simulate_recording([60.0, 90.0], [15.0, 25.0], 5.0, 0.1, seed=12)
    assert np.array_equal(a, b)
    assert np.array_equal(ka["samples"], kb["samples"])
    assert not np.array_equal(a, c)
