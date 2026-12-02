# How many neurons can one electrode tell apart?

**Live app:** https://spike-sort-tara.streamlit.app/

This project simulates extracellular recordings in which the true spike times are known. A from-scratch spike sorter then sorts each recording and is scored against that answer key, to measure how many distinct neurons a single electrode can reliably separate.

Final project for 02-120 Programming for Scientists (CMU, Fall 2026).

## Scientific question

How many distinct neurons can be reliably separated from a single electrode's signal, and how do noise level, waveform similarity and firing rate limit that number?

- **Inspiring paper:** Quian Quiroga, Nadasdy & Ben-Shaul (2004), *Unsupervised spike detection and sorting with wavelets and superparamagnetic clustering*, Neural Computation 16:1661–1687.
- **Related:** Pedreira et al. (2012), *How many neurons can we see with current spike sorting algorithms?*, J. Neurosci. Methods 211:58–65.
- **Data:** none. Everything is simulated, so the ground truth is exact.

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py      # the interactive app
.venv/bin/pytest                    # the test suite
.venv/bin/python sweep.py           # regenerate sweep_results.json (a few minutes)
```

With the same seed and slider settings, the app reproduces the offline sweep exactly.

## Repository layout

| Path | What it holds |
| --- | --- |
| `spikesort/hh.py` | Hodgkin–Huxley membrane model and hand-written integrators (Euler, RK4) |
| `spikesort/extracellular.py` | Extracellular waveform (−C·dV/dt point source), temperature correction, 1/r² distance law, spike width |
| `spikesort/recording.py` | Poisson spike trains with a refractory period, waveform placement, background from distant neurons, full recording plus answer key |
| `spikesort/sorter.py` | Bandpass filter, robust σ, negative-threshold detection, matching to ground truth |
| `spikesort/features.py` | Spike alignment, PCA, Gaussian mixture by EM, BIC, accuracy, refractory violations |
| `spikesort/wavelets.py` | Multilevel Haar transform, KS normality test, coefficient selection |
| `app.py` | Streamlit web app |
| `sweep.py`, `sweep_results.json` | Offline sweep of units found vs. neurons present |
| `tests/` | 104 pytest checks (see below) |
| `README_deviations.md` | Where this project differs from Quiroga et al. (2004), why, and what it costs |
| `journal/` | Session logs (build journal) |

## Pipeline

### 1. Simulator

- **Action potential:** the Hodgkin–Huxley model (V, m, h, n), integrated with a hand-written RK4 solver. Rate constants are temperature-corrected (Q10 = 3) to 18 °C, which brings the spike width to 0.98 ms, close to a mammalian cortical spike.
- **Extracellular waveform:** the soma's ionic current, −C·dV/dt, is treated as a point source, so the recorded spike is negative first. Its amplitude falls off as 1/r² with distance, scaled to 100 µV at 50 µm.
- **Spike trains:** Poisson firing with a 2 ms refractory period. The underlying rate is corrected to λ = r / (1 − rτ), so the measured rate matches the target.
- **Recording:** each neuron's waveform is added at its spike times (overlapping spikes sum), sampled at 24 kHz.
- **Background noise:** a pooled population of distant neurons (150–1000 µm away, 10⁻⁴ neurons/µm³, 5 Hz each), rescaled to a chosen noise level × 100 µV.
- **Answer key:** the trough sample and neuron id of every true spike.

### 2. Sorter

1. **Filter:** zero-phase Butterworth bandpass, 300–6000 Hz by default.
2. **Detect:** negative-only threshold at x < −4σ, with the robust noise estimate σ = median(|x|) / 0.6745 and a 1 ms dead time after each detection.
3. **Align:** cut a 64-sample window (20 before the trough, 44 after) around each trough.
4. **Features:**
   - **Wavelets:** 4-level Haar transform; keep the 3 coefficients least like a normal distribution (largest Kolmogorov–Smirnov distance).
   - **PCA:** the first 2 principal components, as a baseline.
5. **Cluster:** Gaussian mixture model fitted by EM, K = 1–8 tried with restarts, and the lowest BIC wins. Clusters holding at least 8% of spikes count as units; smaller ones are treated as multi-unit or noise.
6. **Score:** match each detection to a true spike within ±0.5 ms, then report detection rate, false positives and assignment accuracy (each cluster mapped to the neuron most of its spikes came from).
7. **Quality check:** the fraction of inter-spike intervals under 2 ms in each cluster (refractory violations).

### 3. Web app

- **Sliders:** number of neurons, nearest distance, spacing between neurons (smaller spacing gives more similar amplitudes), firing rate, noise, duration, seed, feature method, K, and threshold.
- **Panels:** filtered trace with true and sorted spikes, feature space, cluster waveforms, a refractory-violation table, the sweep results, and the EM log-likelihood curve.

## Results

Settings for the sweep: neurons at 40 µm + 20 µm steps, 15 Hz each, noise 0.05, 10 s recordings. Each value is the mean over 5 seeds.

| Neurons present | Units found (wavelets) | Units found (PCA) | Accuracy (wavelets) | Accuracy (PCA) | Detection rate |
| --- | --- | --- | --- | --- | --- |
| 1 | 2.0 | 2.0 | 1.00 | 1.00 | 1.00 |
| 2 | 2.0 | 2.2 | 1.00 | 0.99 | 0.98 |
| 3 | 3.0 | 3.2 | 0.98 | 0.98 | 0.97 |
| 4 | 3.2 | 3.2 | 0.82 | 0.81 | 0.89 |
| 5 | 2.6 | 3.0 | 0.66 | 0.75 | 0.74 |
| 6 | 2.8 | 3.0 | 0.66 | 0.74 | 0.62 |
| 7 | 3.4 | 3.0 | 0.76 | 0.73 | 0.54 |
| 8 | 3.0 | 3.0 | 0.73 | 0.73 | 0.47 |

### The answer

No matter how many neurons are in the simulation, the number of units the sorter finds levels off near 3. This is caused by two things. The first is physics: amplitude falls off as 1/r², so neurons more than about 100 µm from the electrode drop below the 4σ detection threshold, and the detection rate falls from 100% to 47%. The second is merging. Nearby neurons with similar amplitudes end up in the same cluster, and accuracy falls from about 98% to about 73%. The wavelet and PCA features came out about tied overall, with PCA slightly ahead at 5–6 neurons because of that collapse. That’s not too surprising because with a GMM. Quiroga et al. (2004) found the biggest wavelet advantage when pairing wavelets with superparamagnetic clustering (SPC), which can follow clusters of any shape. A GMM instead assumes compact, roughly oval clusters, much like the K-means comparison in that paper, so a better feature set has less room to help. Pedreira et al. (2012) also found that the number of neurons recovered levels off, at 8–10, with most errors coming from neurons merged into one cluster. My ceiling is lower, likely because all my simulated neurons share one waveform shape and differ only in amplitude, which leaves the sorter less to separate them by. Another confounding candidate could be my distance spacing; untested. Finally, in the 1-neuron case, BIC splits the single neuron into 2 units (see Limitations, also note that the 1-neuron row affects the headline number).

## Checks

| Check | Where | Status |
| --- | --- | --- |
| HH spike width ≈ 1 ms after temperature correction | `test_extracellular.py` | passes (0.98 ms) |
| Integrator accuracy (RK4 vs. Euler, step-size convergence) | `test_hh.py`, `test_hh_parts.py` | passes |
| Poisson rate with dead-time correction; no ISIs < 2 ms | `test_recording.py` | passes |
| Robust σ recovers true σ; plain std is inflated by spikes | `test_sorter.py` | passes |
| Fraction of noise samples below −4σ ≈ 3.2 × 10⁻⁵ (one-sided) | — | **no separate test yet** |
| Detections per sample on white noise ≈ 3.2 × 10⁻⁵ | `test_sorter.py` | passes |
| False detections/s on filtered noise match Rice's formula | — | **not done yet** |
| Haar transform inverts exactly; hand-computed 8-sample example | `test_wavelets.py` | passes |
| EM recovers a known mixture; log-likelihood never decreases | `test_features.py` | passes |
| BIC picks the right K on a synthetic mixture | `test_features.py` | passes |
| Two very different neurons sort with > 90% accuracy | `test_features.py` | passes |
| Refractory violations ≈ 0 for a clean unit, ~3% for a merged one | `test_features.py` | passes |
| Same seed → same result in app and offline | manual | passes |

## Differences from Quiroga et al. (2004)

See [README_deviations.md](README_deviations.md) for the full write-up. In short:

1. **Filter band:** 300–6000 Hz like the paper, but adjustable.
2. **Polarity:** negative-only detection, because HH extracellular spikes are negative first.
3. **Clustering:** GMM + EM + BIC instead of superparamagnetic clustering, so the fair comparison is the paper's K-means result.
4. **Waveforms:** HH-derived instead of recorded; background from distant neurons.

Further choices made during the build:
- 3 wavelet coefficients instead of the paper's 10, because a GMM in 10 dimensions under BIC found too few units.
- A unit means a cluster with at least 8% of spikes.
- The background is a pooled Poisson process without per-neuron refractoriness.

## Limitations

- All neurons share one waveform shape and differ only in amplitude. Real neurons also differ in shape, which should make them easier to separate.
- BIC sometimes splits one neuron into 2 clusters (the 1-neuron row above). The cause is untested.
- With wavelet features, the GMM sometimes collapses to 1 unit at 6+ neurons. One untested hypothesis is that heavy-tailed coefficients mislead the KS selection.
- 1/r² is too steep close to the cell and ignores the dipole's orientation.
- There is no electrode drift, bursting, or neuron-to-neuron variation in spike shape over time.

## How this was built

I wrote the core science functions: the HH integrator, spike trains, waveform placement, background radii, filter, robust σ, detection, matching, alignment, PCA, the Haar transform, coefficient selection, and refractory violations. Claude Code (an AI assistant) taught each concept before I coded it, wrote the test suite and the plumbing (the EM loop, BIC, accuracy mapping, inverse Haar, the app and the sweep script), and coached me through bugs. Some topics (EM, BIC, KS) were covered quickly before the demo and studied in depth afterward. The full sessions are in `journal/`.

## What I learned

I think the most important I got from this project was confidence that I could learn things properly even with AI. I'm really excited to keep building and learning more with what I've learned from this project and maybe try some hardware projects in the future since I know how signal processing works now! 
