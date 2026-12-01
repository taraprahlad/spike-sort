"""Tier 2: cut out aligned spikes, reduce them to a few features, cluster with EM-GMM.

waveform window: PRE samples before the trough and POST after (Quiroga: 64 samples,
20 before the peak at 24 kHz). the trough sits at column PRE of every row.
"""

import numpy as np

PRE = 20
POST = 44


# ---------- alignment ----------

def cut_spikes(x, troughs, pre=PRE, post=POST):
    """matrix of shape (n_kept, pre + post): row i is x[trough - pre : trough + post].

    detect() already put each detection on its trough, so every row is aligned on the trough.
    drop spikes whose window would run past either end of x.
    returns (spikes, kept) where kept is a boolean mask over `troughs`.
    """
    troughs = np.asarray(troughs)
    kept = (troughs - pre >= 0) & (troughs + post <= len(x))
    t = troughs[kept]
    offsets = np.arange(-pre, post)
    idx = t[:, None] + offsets
    spikes = x[idx]
    return spikes, kept
    


# ---------- PCA ----------

def pca(spikes, n_components=3):
    """project spikes onto their first n_components principal components.

    1. subtract the mean waveform (each column's mean)
    2. U, S, Vt = np.linalg.svd(centered, full_matrices=False)   (plumbing)
       rows of Vt are the principal directions, largest variance first
    3. features = centered @ (first n_components rows of Vt).T
    returns features of shape (n_spikes, n_components).
    """
    centered = spikes - spikes.mean(axis=0)
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ Vt[:n_components].T
    


# ---------- Gaussian mixture by EM ----------

def gaussian_logpdf(X, mean, cov):
    """log N(x | mean, cov) for every row x of X (plumbing, already written)."""
    d = X.shape[1]
    diff = X - mean
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, diff.T)                       # (d, n)
    log_det = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (d * np.log(2 * np.pi) + log_det + np.sum(z**2, axis=0))


def e_step(X, weights, means, covs):
    """responsibilities R (n, K): R[i, k] = P(spike i came from cluster k), and log-likelihood.

    log p_ik = log weights[k] + gaussian_logpdf(X, means[k], covs[k])
    R[i, k] = p_ik / sum_k p_ik      (do it in logs: subtract each row's max before exp)
    log-likelihood = sum over i of log(sum_k p_ik)
    """
    n, K = X.shape[0], len(weights)
    log_p = np.empty((n, K))
    for k in range(K):
        log_p[:, k] = np.log(weights[k]) + gaussian_logpdf(X, means[k], covs[k])
    m = log_p.max(axis=1, keepdims=True)
    p = np.exp(log_p - m)
    row_sum = p.sum(axis=1, keepdims=True)
    R = p / row_sum
    loglik = np.sum(m[:, 0] + np.log(row_sum[:, 0]))
    return R, loglik
    


def m_step(X, R, reg=1e-6):
    """new weights (K,), means (K, d), covs (K, d, d) from responsibilities R (n, K).

    N_k = sum_i R[i, k]                 weights = N_k / n
    means[k] = sum_i R[i, k] x_i / N_k
    covs[k]  = sum_i R[i, k] (x_i - means[k])(x_i - means[k])^T / N_k  + reg * identity
    """
    n, d = X.shape
    K = R.shape[1]
    N_k = R.sum(axis=0)
    weights = N_k / n
    means = (R.T @ X) / N_k[:, None]
    covs = np.empty((K, d, d))
    for k in range(K):
        diff = X - means[k]
        covs[k] = (R[:, k, None] * diff).T @ diff / N_k[k] + reg * np.eye(d)
    return weights, means, covs
    


def fit_gmm(X, K, rng, n_iter=200, tol=1e-6):
    """EM from K random spikes as starting means (plumbing loop around your two steps).

    returns dict with weights, means, covs, labels (most likely cluster per spike),
    and loglik (list, one value per iteration; must never decrease).
    """
    n, d = X.shape
    means = X[rng.choice(n, K, replace=False)]
    covs = np.array([np.cov(X.T) + 1e-6 * np.eye(d)] * K)
    weights = np.full(K, 1.0 / K)
    loglik = []
    for _ in range(n_iter):
        R, ll = e_step(X, weights, means, covs)
        loglik.append(ll)
        if len(loglik) > 1 and abs(loglik[-1] - loglik[-2]) < tol * abs(loglik[-1]):
            break
        weights, means, covs = m_step(X, R)
    R, ll = e_step(X, weights, means, covs)
    return {"weights": weights, "means": means, "covs": covs,
            "labels": np.argmax(R, axis=1), "loglik": loglik, "final_loglik": ll}


def bic(X, fit):
    """BIC = -2 log L + p log n, p = free parameters (plumbing). lower is better."""
    n, d = X.shape
    K = len(fit["weights"])
    p = (K - 1) + K * d + K * d * (d + 1) / 2
    return -2.0 * fit["final_loglik"] + p * np.log(n)


def best_gmm(X, rng, k_max=6, n_restarts=3):
    """fit K = 1..k_max (best of n_restarts each) and keep the lowest BIC."""
    best = None
    for K in range(1, k_max + 1):
        for _ in range(n_restarts):
            if K > len(X):
                continue
            f = fit_gmm(X, K, rng)
            f["bic"] = bic(X, f)
            if best is None or f["bic"] < best["bic"]:
                best = f
    return best


# ---------- accuracy ----------

def assignment_accuracy(labels, true_ids):
    """fraction of matched spikes whose cluster maps to the right neuron (plumbing).

    each cluster is mapped to the true neuron most of its spikes came from.
    """
    labels, true_ids = np.asarray(labels), np.asarray(true_ids)
    if len(labels) == 0:
        return 0.0
    correct = 0
    for c in np.unique(labels):
        ids = true_ids[labels == c]
        correct += np.max(np.bincount(ids))
    return correct / len(labels)


def refractory_violations(samples, fs, refractory_ms=2.0):
    """fraction of inter-spike intervals shorter than refractory_ms in one cluster.

    samples: spike sample indices of ONE cluster (any order).
    sort them, take consecutive differences (ISIs, in samples), convert refractory_ms
    to samples, and return the fraction of ISIs below it. fewer than 2 spikes -> 0.0.
    a clean single unit should be ~0; a cluster merging two neurons is clearly above 0.
    """
    s = np.sort(np.asarray(samples))
    if len(s) < 2:
        return 0.0
    isi = np.diff(s)
    limit = refractory_ms * 1e-3 * fs
    return float(np.mean(isi < limit))
