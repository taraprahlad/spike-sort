"""the spike sorter: filter -> detect -> align -> features -> cluster -> score.

Tier 1 (this part): bandpass filter, robust noise estimate, negative-only threshold
detection with dead time, and detection scoring against the answer key.
"""

import numpy as np
from scipy import signal


# ---------- filtering ----------

def bandpass(x, fs, low=300.0, high=6000.0, order=4):
    """zero-phase Butterworth bandpass of trace x (sampled at fs Hz), band low..high Hz.

    design (plumbing): signal.butter(order, [low, high], btype="band", fs=fs, output="sos")
    apply zero-phase: signal.sosfiltfilt(sos, x) runs the filter forward then backward,
    so phase shifts cancel and troughs stay where they were.
    """
    sos = signal.butter(order, [low, high], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)
    


# ---------- detection ----------

def robust_sigma(x):
    """noise std estimated from the median: median(|x|) / 0.6745.

    spikes are rare and big, so they barely move the median, unlike np.std.
    """
    return np.median(np.abs(x)) / 0.6745


def detect(x, fs, threshold=4.0, dead_time_ms=1.0):
    """trough sample of every detected spike in the filtered trace x (int array, sorted).

    - a detection starts where x first goes below -threshold * robust_sigma(x)
    - its trough is the minimum of x in the dead_time window starting at that crossing
    - after a detection, ignore crossings for dead_time_ms (from the crossing)
    """
    thr = -threshold * robust_sigma(x)
    dead = int(round(dead_time_ms * 1e-3 * fs))
    below = x < thr
    crossings = np.flatnonzero(below[1:] & ~below[:-1]) + 1
    troughs = []
    last = -dead
    for c in crossings:
        if c < last + dead:
            continue
        window = x[c : c + dead]
        troughs.append(c + np.argmin(window))
        last = c
    return np.array(troughs, dtype=int)


# ---------- scoring ----------

def match_spikes(detected, true_samples, fs, window_ms=0.5):
    """for each true spike, the index into `detected` of its match, or -1 if missed.

    a detection matches a true spike if they are within window_ms of each other.
    each detection may be used at most once. both inputs are sorted sample indices.
    """
    win = int(round(window_ms * 1e-3 * fs))
    match = np.full(len(true_samples), -1)
    used = np.zeros(len(detected), dtype=bool)
    for i, t in enumerate(true_samples):
        lo = np.searchsorted(detected, t - win, side="left")
        hi = np.searchsorted(detected, t + win, side="right")
        candidates = [k for k in range(lo, hi) if not used[k]]
        if candidates:
            k = min(candidates, key=lambda k: abs(detected[k] - t))
            match[i] = k
            used[k] = True
    return match

def detection_scores(detected, true_samples, fs, window_ms=0.5):
    """hits, misses and false positives (plumbing on top of match_spikes)."""
    match = match_spikes(detected, true_samples, fs, window_ms)
    hits = int(np.sum(match >= 0))
    return {"hits": hits,
            "misses": len(true_samples) - hits,
            "false_positives": len(detected) - hits,
            "detection_rate": hits / max(len(true_samples), 1)}
