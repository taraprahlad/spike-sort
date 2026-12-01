"""Small checks for each function Tara writes, run before the whole-model checks in test_hh.py.

Run one group at a time, e.g.:  .venv/bin/pytest -v -k ionic
"""

import numpy as np
import pytest

from spikesort import hh


# --- ionic_currents ---------------------------------------------------------

def test_ionic_all_gates_open_at_0_mv():
    # Every gate open, V = 0: each current is just g_max * (0 - E).
    i_na, i_k, i_l = hh.ionic_currents(np.array([0.0, 1.0, 1.0, 1.0]))
    assert i_na == pytest.approx(-6000.0)    # 120 * (0 - 50): inward, so negative
    assert i_k == pytest.approx(2772.0)      # 36 * (0 + 77): outward, so positive
    assert i_l == pytest.approx(16.3161)     # 0.3 * (0 + 54.387)


def test_ionic_gate_powers():
    # Gates at 0.5 test the m^3 h and n^4 powers.
    i_na, i_k, i_l = hh.ionic_currents(np.array([-65.0, 0.5, 0.5, 0.5]))
    assert i_na == pytest.approx(-862.5)     # 120 * 0.5^3 * 0.5 * (-115)
    assert i_k == pytest.approx(27.0)        # 36 * 0.5^4 * 12
    assert i_l == pytest.approx(-3.1839)     # 0.3 * (-65 + 54.387)


def test_ionic_currents_cancel_at_rest():
    # At rest the three currents balance, which is what makes it rest.
    total = sum(hh.ionic_currents(hh.steady_state(hh.V_REST)))
    assert abs(total) < 0.01


# --- hh_rhs -----------------------------------------------------------------

def test_rhs_is_zero_at_rest():
    dy = hh.hh_rhs(0.0, hh.steady_state(hh.V_REST), hh.no_current)
    assert dy.shape == (4,)
    assert np.allclose(dy, 0.0, atol=0.01)


def test_rhs_injected_current_drives_v_only():
    # 10 uA/cm^2 into a cell at rest: dV/dt = 10 / C_M, gates not yet moving.
    dy = hh.hh_rhs(0.0, hh.steady_state(hh.V_REST), lambda t: 10.0)
    assert dy[0] == pytest.approx(10.0, abs=0.01)
    assert np.allclose(dy[1:], 0.0, atol=1e-9)


def test_rhs_uses_the_time_argument():
    # Current equal to t, evaluated at t = 3: dV/dt should be about 3.
    dy = hh.hh_rhs(3.0, hh.steady_state(hh.V_REST), lambda t: t)
    assert dy[0] == pytest.approx(3.0, abs=0.01)


def test_rhs_gate_equations():
    # m = 0 and n = 0: all gates closed, so dm/dt = alpha_m, dn/dt = alpha_n.
    # h = 1: all open, so dh/dt = -beta_h.
    alpha_m, beta_m, alpha_h, beta_h, alpha_n, beta_n = hh.rates(-65.0)
    dy = hh.hh_rhs(0.0, np.array([-65.0, 0.0, 1.0, 0.0]), hh.no_current)
    assert dy[1] == pytest.approx(alpha_m)
    assert dy[2] == pytest.approx(-beta_h)
    assert dy[3] == pytest.approx(alpha_n)


def test_rhs_gate_equations_closing_terms():
    # The opposite case: m = 1 and n = 1 (all open), h = 0 (all closed),
    # so dm/dt = -beta_m, dh/dt = alpha_h, dn/dt = -beta_n.
    alpha_m, beta_m, alpha_h, beta_h, alpha_n, beta_n = hh.rates(-65.0)
    dy = hh.hh_rhs(0.0, np.array([-65.0, 1.0, 0.0, 1.0]), hh.no_current)
    assert dy[1] == pytest.approx(-beta_m)
    assert dy[2] == pytest.approx(alpha_h)
    assert dy[3] == pytest.approx(-beta_n)


# --- rk4_step ---------------------------------------------------------------

def test_rk4_exponential_one_step():
    # dy/dt = y from y = 1. One RK4 step matches the Taylor series of e^dt
    # through dt^4: 1 + dt + dt^2/2 + dt^3/6 + dt^4/24.
    dt = 0.1
    expected = 1 + dt + dt**2 / 2 + dt**3 / 6 + dt**4 / 24
    y1 = hh.rk4_step(lambda t, y: y, 0.0, np.array([1.0]), dt)
    assert y1[0] == pytest.approx(expected, rel=1e-12)


def test_rk4_exact_for_cubic_in_time():
    # dy/dt = 3t^2 from t = 2 to 3: exact answer 3^3 - 2^3 = 19.
    # RK4 gets this exactly only if every slope is taken at the right time.
    y1 = hh.rk4_step(lambda t, y: 3 * t**2 * np.ones_like(y), 2.0, np.array([0.0]), 1.0)
    assert y1[0] == pytest.approx(19.0, rel=1e-12)


def test_rk4_does_not_change_its_input():
    y0 = np.array([1.0, 2.0])
    hh.rk4_step(lambda t, y: -y, 0.0, y0, 0.1)
    assert np.array_equal(y0, [1.0, 2.0])
