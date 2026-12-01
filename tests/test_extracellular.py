"""Checks for the extracellular waveform step (CLAUDE.md: spike width ~1 ms, negative first).

Width definition used throughout: the time from the first to the last sample
whose |w| is above WIDTH_FRACTION (10%) of the trough depth. It covers the
trough and the positive phase, and unlike trough-to-peak it does not jump
when the positive phase's two humps swap which one is taller.
"""

import numpy as np
import pytest

from spikesort import extracellular as ex
from spikesort import hh


# ---------- temperature correction (hh.py) ----------

def test_q10_factor_values():
    assert hh.q10_factor(6.3) == pytest.approx(1.0)    # HH's own temperature: no change
    assert hh.q10_factor(16.3) == pytest.approx(3.0)   # 10 degrees warmer: 3x faster
    assert hh.q10_factor(26.3) == pytest.approx(9.0)


def test_phi_speeds_up_gates_but_not_voltage():
    # Your quiz proof: phi multiplies dm/dt, dh/dt, dn/dt; dV/dt has no alpha or beta.
    y = np.array([-50.0, 0.1, 0.5, 0.4])
    slow = hh.hh_rhs(0.0, y, hh.no_current)
    fast = hh.hh_rhs(0.0, y, hh.no_current, phi=3.0)
    assert fast[0] == pytest.approx(slow[0])
    assert np.allclose(fast[1:], 3.0 * slow[1:])


def test_default_temperature_changes_nothing():
    i_ext = hh.pulse(5.0, 1.0, 10.0)
    _, y_default = hh.simulate(15.0, 0.01, i_ext=i_ext)
    _, y_63 = hh.simulate(15.0, 0.01, i_ext=i_ext, temperature=6.3)
    assert np.array_equal(y_default, y_63)


def test_heat_block_at_37_degrees():
    # Your prediction: gates ~29x faster, membrane not, so V never gets up.
    _, y = ex.simulate_spike(37.0)
    assert hh.count_spikes(y[:, 0]) == 0


# ---------- source model ----------

def test_source_current_shape_and_sum():
    _, y = ex.simulate_spike(6.3)   # fixed temperature: this test checks only the arithmetic
    w = ex.source_current(y)
    assert w.shape == (len(y),)
    i_na, i_k, i_l = hh.ionic_currents(y[5])
    assert w[5] == pytest.approx(i_na + i_k + i_l)


def test_source_current_is_minus_c_dvdt_without_injection():
    # Section 3 of the lesson: with i_ext = 0, i_ion = -C dV/dt at every instant.
    dt = 0.01
    _, y = ex.simulate_spike(ex.TEMPERATURE, dt=dt)
    w = ex.source_current(y)
    minus_c_dvdt = -hh.C_M * np.gradient(y[:, 0], dt)
    assert np.max(np.abs(w - minus_c_dvdt)) < 0.02 * np.abs(w).max()


# ---------- width measurement ----------

def test_spike_width_hand_example():
    # trough -10, so threshold is |w| > 1. Samples above it: indices 3, 4, 5, 8, 9.
    # The -1 and +1 samples are exactly at threshold and do not count.
    w = np.array([0, 0, -0.5, -5, -10, -6, -1, 1, 3, 2, 0.5, 0])
    assert ex.spike_width(w, dt=0.1) == pytest.approx((9 - 3) * 0.1)


def test_temperature_chosen():
    assert ex.TEMPERATURE is not None, "set TEMPERATURE in extracellular.py"


def test_waveform_is_negative_first():
    _, y = ex.simulate_spike(ex.TEMPERATURE)
    w = ex.extracellular_waveform(y, ex.R_REF)
    first_big = np.nonzero(np.abs(w) > ex.WIDTH_FRACTION * np.abs(w).max())[0][0]
    assert w[first_big] < 0               # the first sizeable deflection is down
    assert np.argmin(w) < np.argmax(w)    # trough before the positive peak
    assert -w.min() > w.max()             # and the trough is the bigger phase


def test_width_too_slow_without_correction():
    _, y = ex.simulate_spike(6.3)
    assert ex.spike_width(ex.source_current(y), dt=0.01) > 2.0


def test_width_about_1ms_after_correction():
    _, y = ex.simulate_spike(ex.TEMPERATURE)
    width = ex.spike_width(ex.source_current(y), dt=0.01)
    assert 0.8 <= width <= 1.2, f"width {width:.2f} ms at {ex.TEMPERATURE} C"


# ---------- distance scaling ----------

def test_distance_law_chosen():
    assert ex.DISTANCE_LAW in (1, 2), "set DISTANCE_LAW to 1 or 2 in extracellular.py"


def test_scale_is_one_at_reference_distance():
    assert ex.distance_scale(ex.R_REF) == pytest.approx(1.0)


@pytest.mark.parametrize("r", [20.0, 50.0, 75.0, 150.0])
def test_doubling_distance(r):
    expected = 0.5 if ex.DISTANCE_LAW == 1 else 0.25
    assert ex.distance_scale(2 * r) / ex.distance_scale(r) == pytest.approx(expected)


def test_waveform_shape_does_not_change_with_distance():
    _, y = ex.simulate_spike(ex.TEMPERATURE)
    near = ex.extracellular_waveform(y, 50.0)
    far = ex.extracellular_waveform(y, 100.0)
    assert np.allclose(far, near * 0.5 ** ex.DISTANCE_LAW)
