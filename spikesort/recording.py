"""full recording: Poisson spike trains, waveforms placed at spike times, background noise.

pieces:
- spike trains: Poisson with a dead-time refractory period. each ISI = REFRACTORY + an
  exponential interval, so the exponential's rate must be raised to hit the requested rate.
- units: the HH waveform is normalized so its trough is -1, then multiplied by
  A_REF * distance_scale(r). A_REF (uV at R_REF) is a chosen scale, not derived;
  only ratios (noise / spike size) matter for sorting.
- placement: waveforms are added into the trace (superposition), so overlapping spikes sum.
- background: many distant neurons, uniform density in a shell r_min..r_max.
  under 1/r^2 the total power converges as r_max grows (shell power ~ r^2 * r^-4).
- answer key: the sample where each true spike's trough was placed, and its neuron id.
"""

import numpy as np
from scipy.signal import fftconvolve

from spikesort import extracellular as ex

FS = 24000.0           # Hz, sampling rate of the recording (Quiroga 2004 used 24 kHz)
REFRACTORY = 0.002     # s, dead time after each spike
A_REF = 100.0          # uV, trough depth of a neuron at ex.R_REF
TEMPLATE_MS = 4.0      # ms of the HH waveform kept (>99.9% of its energy)

R_MIN_BG = 150.0       # um, background neurons start here (closer ones are sortable units)
R_MAX_BG = 1000.0      # um
DENSITY_BG = 1e-4      # neurons per um^3 (real cortex ~1e-4)
RATE_BG = 5.0          # Hz, firing rate of each background neuron


# ---------- spike trains ----------

def corrected_rate(rate, refractory=REFRACTORY):
    """rate (Hz) to give the exponential part of the ISI so the train's mean rate is `rate`.

    with ISI = refractory + Exp(mean 1/lam), the mean rate is 1 / (refractory + 1/lam).
    raise ValueError if no lam can reach `rate` (rate * refractory >= 1).
    """
    if (rate * refractory) >= 1:
        raise ValueError("More dead time than total time! Is your neuron dead???")
    return rate/(1 - (rate * refractory)) 


def spike_train(rate, duration, rng, refractory=REFRACTORY):
    """spike times (s), sorted, all in [0, duration), with mean rate `rate` (Hz).

    every interval between consecutive spikes is refractory + an exponential interval.
    use corrected_rate, and draw the exponential intervals with rng.exponential.
    tip: draw more intervals than you expect to need, cumulative-sum them,
    then keep only the times below duration.
    """
    l = corrected_rate(rate, refractory) 
    intervals = int((rate * duration) + 5 * ((rate * duration)**0.5) + 10)
    isi = refractory + rng.exponential((1/l), intervals)
    spike_times = np.cumsum(isi)
    spikes = spike_times[spike_times < duration]
    return spikes



# ---------- waveform in uV on the recording's sample grid (plumbing) ----------

def make_template(fs=FS):
    """HH extracellular waveform resampled to fs and normalized so its trough is -1.

    returns (template, trough_index). a neuron at distance r is
    A_REF * ex.distance_scale(r) * template.
    """
    t, y = ex.simulate_spike(ex.TEMPERATURE)
    w = ex.source_current(y)
    t_new = np.arange(0.0, TEMPLATE_MS, 1000.0 / fs)   # ms
    template = np.interp(t_new, t, w)
    template = template / abs(template.min())
    return template, int(np.argmin(template))


# ---------- placing waveforms ----------

def place_waveforms(n_samples, template, trough_index, trough_samples, amplitudes):
    """trace of length n_samples with amplitudes[i] * template placed so that its trough
    lands on sample trough_samples[i].

    - overlapping spikes add.
    - spikes near either end are cut off at the edge (only the part inside the trace is kept).
    - amplitudes is an array the same length as trough_samples (uV; trough of spike i is
      -amplitudes[i]).
    """
    trace = np.zeros(n_samples)
    for k, amp in zip(trough_samples, amplitudes):
        start = k - trough_index
        end = start + len(template)
        low, high = max(start, 0), min(end, n_samples)
        if low >= high:
            continue
        trace[low:high] += amp * template[low - start : high - start]
    return trace
    




# ---------- background ----------

def background_radii(n, r_min, r_max, rng):
    """n distances (um), uniform in the VOLUME of the shell r_min..r_max, so p(r) ~ r^2.

    invert the CDF: solve CDF(r) = u for r, with u = rng.random(n).
    """
    u = rng.random(n)
    radius = (r_min**3 + u * (r_max**3 - r_min**3))**(1/3)
    return radius


def background(duration, rng, density=DENSITY_BG, r_min=R_MIN_BG, r_max=R_MAX_BG,
               rate=RATE_BG, fs=FS):
    """summed spikes (uV) of every neuron in the shell, at constant density, no rescaling.

    pooled Poisson: N neurons each firing Poisson at `rate` together fire Poisson at N * rate,
    so we draw all background spikes at once, give each a distance from background_radii,
    and ignore per-neuron refractoriness (it doesn't change the noise level).
    all background spikes share one template, so the trace is an impulse train
    (amplitude at each trough sample) convolved with the template: fast even for 10^7 spikes.
    """
    template, trough_index = make_template(fs)
    n_samples = int(round(duration * fs))
    volume = 4.0 / 3.0 * np.pi * (r_max**3 - r_min**3)
    n_spikes = rng.poisson(density * volume * rate * duration)
    troughs = rng.integers(0, n_samples, n_spikes)
    radii = background_radii(n_spikes, r_min, r_max, rng)

    impulses = np.zeros(n_samples)
    np.add.at(impulses, troughs, A_REF * ex.distance_scale(radii))
    full = fftconvolve(impulses, template)          # waveform starts at each impulse
    return full[trough_index:trough_index + n_samples]   # shift so troughs land on impulses


# ---------- full recording ----------

def simulate_recording(distances, rates, duration, noise_level, seed, fs=FS):
    """trace (uV) of sortable units plus background, and the answer key.

    distances, rates: one entry per unit (um, Hz).
    noise_level: background std as a fraction of A_REF (Quiroga's noise levels are 0.05-0.2).
    returns (trace, key) where key has
        "samples":    trough sample of every true spike, sorted by time
        "neuron_ids": which unit (index into distances) fired it
    """
    rng = np.random.default_rng(seed)
    template, trough_index = make_template(fs)
    n_samples = int(round(duration * fs))

    samples, ids, amps = [], [], []
    for i, (r, rate) in enumerate(zip(distances, rates)):
        times = spike_train(rate, duration, rng)
        samples.append(np.round(times * fs).astype(int))
        ids.append(np.full(len(times), i))
        amps.append(np.full(len(times), A_REF * ex.distance_scale(r)))
    samples = np.concatenate(samples) if samples else np.zeros(0, dtype=int)
    ids = np.concatenate(ids) if ids else np.zeros(0, dtype=int)
    amps = np.concatenate(amps) if amps else np.zeros(0)

    keep = samples < n_samples            # rounding can push a spike at the very end over
    samples, ids, amps = samples[keep], ids[keep], amps[keep]
    order = np.argsort(samples, kind="stable")
    samples, ids, amps = samples[order], ids[order], amps[order]

    trace = place_waveforms(n_samples, template, trough_index, samples, amps)

    if noise_level > 0:
        bg = background(duration, rng, fs=fs)
        trace = trace + bg * (noise_level * A_REF / bg.std())

    return trace, {"samples": samples, "neuron_ids": ids}
