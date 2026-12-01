"""extracellular waveform: what an electrode near the soma records during one HH spike.

source model: the soma's total ionic current i_ion(t) (outward positive) is a
point current at the soma. the return current leaves through the dendrites and
axon, assumed far away and spread out, so it is ignored. with no injected
current, i_ion = -C dV/dt, so the waveform looks like minus the derivative of
the action potential: a sharp negative trough, then a smaller, slower positive phase.

units: the waveform is in uA/cm^2 times a dimensionless distance factor.
converting to microvolts happens later, when the recording is built.
"""

import numpy as np

from spikesort import hh

# temperature (degrees C) that makes spike_width about 1 ms (0.98 ms), found by a sweep.
TEMPERATURE = 18

# 1 = monopole (1/r), 2 = dipole (1/r^2). reason in README_deviations.md, section 4.
DISTANCE_LAW = 2

R_REF = 50.0          # um; distance_scale(R_REF) == 1
WIDTH_FRACTION = 0.1  # width = span where |w| is above this fraction of the trough depth


def source_current(y):
    """total ionic current i_na + i_k + i_l (outward positive) at every time step.

    y is a trajectory from hh.simulate, shape (n_steps + 1, 4).
    returns an array of shape (n_steps + 1,).
    """
    i_na, i_k, i_l = hh.ionic_currents(y.T)
    return i_na + i_k + i_l


def distance_scale(r):
    """amplitude factor for a neuron at distance r (um), equal to 1 at R_REF.

    doubling r must multiply it by 1/2 (DISTANCE_LAW = 1) or 1/4 (DISTANCE_LAW = 2).

    """
    return 1/((r/R_REF)**DISTANCE_LAW) 


def extracellular_waveform(y, r):
    """waveform seen by an electrode at distance r (um) from the soma.
    """
    return source_current(y) * distance_scale(r)


def spike_width(w, dt):
    """width of waveform w in ms: time from the first to the last sample
    whose |w| is strictly above WIDTH_FRACTION times the trough depth |min(w)|.

    hint for choosing TEMPERATURE: loop over a few temperatures, call
    simulate_spike(T), and print spike_width(source_current(y), dt).

    """
    threshold = abs(np.min(w)) * WIDTH_FRACTION
    is_big = np.abs(w) > threshold
    indices = np.nonzero(is_big)[0]
    return (indices[-1] - indices[0]) * dt


    


def simulate_spike(temperature, dt=0.01, t_max=15.0, v0=-45.0):
    """one spike with no injected current: start at rest but with V raised to v0.

    no pulse, so i_ext = 0 the whole time and source_current is exactly
    -C dV/dt (a pulse would add i_ext to the total membrane current).
    returns (t, y) like hh.simulate.
    """
    y0 = hh.steady_state(hh.V_REST)
    y0[0] = v0
    return hh.simulate(t_max, dt, y0=y0, temperature=temperature)
