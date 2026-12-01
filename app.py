"""Streamlit app: simulate a recording with known ground truth, sort it, score it.

run locally:  .venv/bin/streamlit run app.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from spikesort import features as fe
from spikesort import recording as rec
from spikesort import sorter as so
from spikesort import wavelets as wv

FS = rec.FS
COLORS = plt.cm.tab10.colors

st.set_page_config(page_title="How many neurons can one electrode see?", layout="wide")
st.title("How many neurons can one electrode tell apart?")
st.caption("Simulated single-electrode recording (Hodgkin–Huxley spikes, 1/r² distance law, "
           "background from distant neurons) with exact ground truth, sorted by a from-scratch "
           "pipeline: bandpass → negative 4σ detection → Haar wavelets (KS-selected) or PCA → Gaussian mixture (EM) with BIC.")

# ---------- controls ----------
with st.sidebar:
    st.header("Recording")
    n_neurons = st.slider("Number of neurons", 1, 6, 3)
    nearest = st.slider("Nearest neuron distance (µm)", 30, 80, 40)
    spacing = st.slider("Distance between neurons (µm) — smaller = more similar",
                        5, 40, 20)
    rate = st.slider("Firing rate per neuron (Hz)", 2, 50, 15)
    noise = st.slider("Noise level (σ / 100 µV)", 0.02, 0.25, 0.05, step=0.01)
    duration = st.slider("Duration (s)", 5, 30, 10)
    seed = st.number_input("Random seed", 0, 10_000, 1)
    st.header("Sorter")
    feature_choice = st.radio("Features", ["Wavelets (Haar + KS)", "PCA"],
                              help="Wavelets: 4-level Haar transform, keep the 3 least-normal "
                                   "coefficients (KS test). PCA: first 2 principal components.")
    k_choice = st.selectbox("Number of clusters", ["auto (BIC)"] + [str(k) for k in range(1, 9)])
    threshold = st.slider("Detection threshold (σ)", 3.0, 6.0, 4.0, step=0.5)

distances = [nearest + i * spacing for i in range(n_neurons)]


@st.cache_data(show_spinner="Simulating and sorting…")
def run(distances, rate, noise, duration, seed, k_choice, threshold, feature_choice):
    trace, key = rec.simulate_recording(list(distances), [rate] * len(distances),
                                        duration, noise, seed=int(seed))
    x = so.bandpass(trace, FS)
    d = so.detect(x, FS, threshold=threshold)
    spikes, kept = fe.cut_spikes(x, d)
    d = d[kept]
    if feature_choice.startswith("Wavelets"):
        feats, _ = wv.wavelet_features(spikes, n_coeffs=3)
    else:
        feats = fe.pca(spikes, 2)
    rng = np.random.default_rng(int(seed))
    if k_choice.startswith("auto"):
        fit = fe.best_gmm(feats, rng, k_max=8)
    else:
        fit = fe.fit_gmm(feats, min(int(k_choice), len(feats)), rng)
    match = so.match_spikes(d, key["samples"], FS)
    hit = match >= 0
    scores = so.detection_scores(d, key["samples"], FS)
    acc = fe.assignment_accuracy(fit["labels"][match[hit]], key["neuron_ids"][hit])
    return trace, x, key, d, spikes, feats, fit, scores, acc


trace, x, key, d, spikes, feats, fit, scores, acc = run(
    tuple(distances), rate, noise, duration, seed, k_choice, threshold, feature_choice)
labels = fit["labels"]
K = len(fit["weights"])
UNIT_MIN = 0.08   # clusters with fewer than 8% of spikes = overlaps / background hits (multi-unit)
n_units = int(np.sum(fit["weights"] >= UNIT_MIN))

# ---------- headline numbers ----------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Neurons present", n_neurons)
c2.metric("Units found", n_units, help=f"clusters holding ≥{UNIT_MIN:.0%} of spikes; "
          f"{K - n_units} smaller cluster(s) treated as multi-unit/noise")
c3.metric("Detection rate", f"{scores['detection_rate']:.0%}")
c4.metric("False positives", scores["false_positives"])
c5.metric("Assignment accuracy", f"{acc:.0%}")
st.caption("Neuron distances (µm): " + ", ".join(f"{r:.0f}" for r in distances)
           + " → trough sizes (µV): "
           + ", ".join(f"{rec.A_REF * (50 / r) ** 2:.0f}" for r in distances))

# ---------- trace ----------
st.subheader("Filtered trace (first 0.5 s): ▼ true spikes, ● sorted spikes coloured by cluster")
n_show = int(0.5 * FS)
t_ms = np.arange(n_show) / FS * 1000
fig, ax = plt.subplots(figsize=(14, 3))
ax.plot(t_ms, x[:n_show], color="0.4", lw=0.6)
thr = -threshold * so.robust_sigma(x)
ax.axhline(thr, color="crimson", ls="--", lw=0.8, label=f"−{threshold}σ")
ts = key["samples"][key["samples"] < n_show]
ax.plot(ts / FS * 1000, np.full(len(ts), x[:n_show].max() * 1.1), "kv", ms=5)
for k in range(K):
    s = d[(labels == k) & (d < n_show)]
    ax.plot(s / FS * 1000, x[s], "o", color=COLORS[k % 10], ms=5)
ax.set_xlabel("time (ms)")
ax.set_ylabel("µV")
ax.legend(loc="lower right")
st.pyplot(fig)

# ---------- features and waveforms ----------
left, right = st.columns(2)
with left:
    st.subheader("Feature space (" + ("wavelets" if feature_choice.startswith("Wav") else "PCA") + ")")
    fig, ax = plt.subplots(figsize=(6, 5))
    for k in range(K):
        m = labels == k
        ax.scatter(feats[m, 0], feats[m, 1], s=6, color=COLORS[k % 10], label=f"cluster {k}")
    ax.set_xlabel("feature 1")
    ax.set_ylabel("feature 2")
    ax.legend(markerscale=2, fontsize=8)
    st.pyplot(fig)
with right:
    st.subheader("Cluster waveforms (mean ± sd)")
    fig, ax = plt.subplots(figsize=(6, 5))
    tw = (np.arange(spikes.shape[1]) - fe.PRE) / FS * 1000
    for k in range(K):
        w = spikes[labels == k]
        if len(w) == 0:
            continue
        mu, sd = w.mean(axis=0), w.std(axis=0)
        ax.plot(tw, mu, color=COLORS[k % 10], label=f"cluster {k} (n={len(w)})")
        ax.fill_between(tw, mu - sd, mu + sd, color=COLORS[k % 10], alpha=0.2)
    ax.set_xlabel("time from trough (ms)")
    ax.set_ylabel("µV")
    ax.legend(fontsize=8)
    st.pyplot(fig)

# ---------- per-cluster quality ----------
st.subheader("Cluster quality: refractory violations (ISIs < 2 ms)")
st.caption("A real neuron cannot fire twice within 2 ms, so a clean unit sits near 0%. "
           "A cluster that merges neurons shows violations. (Detection dead time is 1 ms, "
           "so only 1–2 ms intervals can appear.)")
rows = []
for k in range(K):
    s_k = d[labels == k]
    rows.append({"cluster": k, "spikes": len(s_k),
                 "share of spikes": f"{fit['weights'][k]:.0%}",
                 "unit?": "yes" if fit["weights"][k] >= UNIT_MIN else "multi-unit/noise",
                 "ISI < 2 ms": f"{fe.refractory_violations(s_k, FS):.1%}"})
st.table(rows)

# ---------- sweep ----------
st.subheader("The answer: units found vs. neurons present (offline sweep)")
sweep_file = Path(__file__).parent / "sweep_results.json"
if sweep_file.exists():
    sweep = json.loads(sweep_file.read_text())
    cfg, res = sweep["settings"], sweep["results"]
    ns = sorted({r["n"] for r in res})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for method, color in [("wavelets", COLORS[0]), ("pca", COLORS[1])]:
        for ax, field in zip(axes, ["units", "accuracy", "detection_rate"]):
            vals = [[r[field] for r in res if r["method"] == method and r["n"] == n] for n in ns]
            mean = np.array([np.mean(v) for v in vals])
            sd = np.array([np.std(v) for v in vals])
            ax.errorbar(ns, mean, yerr=sd, marker="o", capsize=3, color=color, label=method)
    axes[0].plot(ns, ns, "k--", lw=0.8, label="perfect")
    axes[0].set_ylabel("units found")
    axes[1].set_ylabel("assignment accuracy")
    axes[2].set_ylabel("detection rate")
    for ax in axes:
        ax.set_xlabel("neurons present")
        ax.legend(fontsize=8)
    st.pyplot(fig)
    st.caption(f"Neurons at {cfg['nearest_um']} µm + {cfg['spacing_um']} µm steps, "
               f"{cfg['rate_hz']} Hz, noise {cfg['noise']}, {cfg['duration_s']:.0f} s, "
               f"mean ± sd over {cfg['seeds']} seeds. Units found level off near 3: under 1/r² "
               "neurons beyond ~100 µm fall below the 4σ threshold (detection rate drops), "
               "and nearby similar neurons merge.")
else:
    st.info("Run `python sweep.py` to generate sweep_results.json.")

# ---------- EM check ----------
with st.expander("EM check: log-likelihood never decreases"):
    fig, ax = plt.subplots(figsize=(6, 2.5))
    ax.plot(fit["loglik"], marker=".")
    ax.set_xlabel("EM iteration")
    ax.set_ylabel("log-likelihood")
    st.pyplot(fig)
    if "bic" in fit:
        st.write(f"Chosen K = {K} by lowest BIC ({fit['bic']:.0f}).")

st.caption("Same seed + same sliders → identical recording and sort. "
           "Not yet included: varied waveform shapes (all neurons share one HH spike, differing only in amplitude).")
