"""offline sweep: units found and accuracy vs. number of neurons present, wavelets vs PCA.

run:  .venv/bin/python sweep.py
writes sweep_results.json, which the app plots (too slow to compute live).
same pipeline and settings as the app's defaults, several seeds per point.
"""

import json

import numpy as np

from spikesort import features as fe
from spikesort import recording as rec
from spikesort import sorter as so
from spikesort import wavelets as wv

FS = rec.FS
NEURONS = range(1, 9)
SEEDS = range(5)
NEAREST, SPACING, RATE, NOISE, DURATION = 40, 20, 15, 0.05, 10.0
UNIT_MIN = 0.08


def one_run(n, seed, method):
    distances = [NEAREST + i * SPACING for i in range(n)]
    trace, key = rec.simulate_recording(distances, [RATE] * n, DURATION, NOISE, seed=seed)
    x = so.bandpass(trace, FS)
    d = so.detect(x, FS)
    spikes, kept = fe.cut_spikes(x, d)
    d = d[kept]
    feats = wv.wavelet_features(spikes, n_coeffs=3)[0] if method == "wavelets" else fe.pca(spikes, 2)
    fit = fe.best_gmm(feats, np.random.default_rng(seed), k_max=8)
    match = so.match_spikes(d, key["samples"], FS)
    hit = match >= 0
    return {"n": n, "seed": seed, "method": method,
            "units": int(np.sum(fit["weights"] >= UNIT_MIN)),
            "accuracy": float(fe.assignment_accuracy(fit["labels"][match[hit]],
                                                     key["neuron_ids"][hit])),
            "detection_rate": float(hit.mean())}


if __name__ == "__main__":
    results = []
    for method in ["wavelets", "pca"]:
        for n in NEURONS:
            for seed in SEEDS:
                r = one_run(n, seed, method)
                results.append(r)
                print(r)
    settings = {"nearest_um": NEAREST, "spacing_um": SPACING, "rate_hz": RATE,
                "noise": NOISE, "duration_s": DURATION, "seeds": len(SEEDS)}
    with open("sweep_results.json", "w") as f:
        json.dump({"settings": settings, "results": results}, f, indent=1)
