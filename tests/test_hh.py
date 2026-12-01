"""Checks for the Hodgkin-Huxley integrator (CLAUDE.md, Week 1)."""

import numpy as np
import pytest

from spikesort import hh


def test_rest_stays_at_rest():
    # With no input, a cell started at rest should stay near -65 mV.
    t, y = hh.simulate(t_max=50.0, dt=0.01)
    assert np.max(np.abs(y[:, 0] - hh.V_REST)) < 0.5


def test_suprathreshold_pulse_gives_one_spike_below_e_na():
    t, y = hh.simulate(t_max=30.0, dt=0.01, i_ext=hh.pulse(5.0, 1.0, 10.0))
    v = y[:, 0]
    assert hh.count_spikes(v) == 1
    assert v.max() < hh.E_NA       # the peak can approach E_Na but never pass it
    assert v.max() > 20.0          # and it is a real spike, not a bump


def test_spike_follows_the_pulse_in_time():
    # Guards against a warped clock (e.g. passing the wrong thing as t to hh_rhs):
    # a pulse starting at 5 ms must give a peak a little after 5 ms, not later.
    t, y = hh.simulate(t_max=30.0, dt=0.01, i_ext=hh.pulse(5.0, 1.0, 10.0))
    assert 5.0 < t[np.argmax(y[:, 0])] < 8.0


def test_subthreshold_pulse_gives_no_spike():
    t, y = hh.simulate(t_max=30.0, dt=0.01, i_ext=hh.pulse(5.0, 1.0, 1.0))
    assert hh.count_spikes(y[:, 0]) == 0


def test_gates_stay_between_0_and_1():
    t, y = hh.simulate(t_max=30.0, dt=0.01, i_ext=hh.pulse(5.0, 1.0, 10.0))
    gates = y[:, 1:]
    assert gates.min() >= 0.0 and gates.max() <= 1.0


def test_halving_dt_barely_changes_the_spike():
    i_ext = hh.pulse(5.0, 1.0, 10.0)
    t1, y1 = hh.simulate(t_max=15.0, dt=0.01, i_ext=i_ext)
    t2, y2 = hh.simulate(t_max=15.0, dt=0.005, i_ext=i_ext)
    peak_time_1 = t1[np.argmax(y1[:, 0])]
    peak_time_2 = t2[np.argmax(y2[:, 0])]
    assert abs(peak_time_1 - peak_time_2) <= 0.01      # within one coarse step
    assert abs(y1[:, 0].max() - y2[:, 0].max()) < 0.1  # peak voltage within 0.1 mV


def _error_ratio(method, dt):
    """How much the error shrinks when dt is halved, estimated from runs at dt, dt/2, dt/4.

    The difference between the dt and dt/2 runs is about C*dt^p, and between
    dt/2 and dt/4 about C*(dt/2)^p, so their ratio is about 2^p. No exact
    solution is needed. The cell starts depolarized to -50 mV with no injected
    current, so the right-hand side is smooth and it fires one spike.
    """
    y0 = hh.steady_state(hh.V_REST)
    y0[0] = -50.0
    runs = [hh.simulate(t_max=10.0, dt=dt / 2**k, y0=y0, method=method)[1][:, 0]
            for k in range(3)]
    # Compare all three runs on the coarse run's time grid.
    v_dt, v_half, v_quarter = runs[0], runs[1][::2], runs[2][::4]
    return np.max(np.abs(v_dt - v_half)) / np.max(np.abs(v_half - v_quarter))


def test_rk4_is_fourth_order():
    # 2^4 = 16
    assert _error_ratio("rk4", 0.02) == pytest.approx(16, rel=0.25)


def test_euler_is_first_order():
    # 2^1 = 2
    assert _error_ratio("euler", 0.01) == pytest.approx(2, rel=0.25)
