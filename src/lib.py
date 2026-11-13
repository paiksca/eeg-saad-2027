"""Core pieces: data loading, preprocessing, linear backward decoder, causal decision rules, the official metric."""
import glob
import os

import numpy as np
from numba import njit
from scipy.signal import lfilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["AVGCAAD2024", "KUL2016", "DTU2018", "USTC2026", "KUL_AAD_UltraHD2021"]
FS = 32


def subject_files(ds):
    return sorted(glob.glob(os.path.join(ROOT, "data", "npz", ds, "sub*.npz")))


def load_subject(path, car=True):
    """Return a list of trials. Each trial is a dict with eeg [T, C] (CAR, z-scored per trial), env [T, 2] (z-scored), att [T] in {0, 1}."""
    z = np.load(path)
    eeg_all, env_all, att_all, tr_all = z["eeg"], z["env"], z["att"], z["trial"]
    mask = z["chmask"]
    out = []
    for t in np.unique(tr_all):
        sel = tr_all == t
        x = eeg_all[sel].astype(np.float64)
        if car:
            x[:, mask] -= x[:, mask].mean(1, keepdims=True)
        sd = x.std(0)
        sd[sd == 0] = 1
        x = (x - x.mean(0)) / sd
        e = env_all[sel].astype(np.float64)
        e = (e - e.mean(0)) / np.where(e.std(0) == 0, 1, e.std(0))
        a = att_all[sel].astype(int) - 1
        if (a < 0).any():
            keep = a >= 0
            x, e, a = x[keep], e[keep], a[keep]
        out.append({"eeg": x.astype(np.float32), "env": e.astype(np.float32), "att": a, "mask": mask})
    return out


def lagged(x, lags):
    """Design matrix with x(t + l) for l in lags (post-stimulus lags: EEG after the envelope), zero padded."""
    T, C = x.shape
    out = np.zeros((T, C * len(lags)), dtype=x.dtype)
    for i, l in enumerate(lags):
        if l >= 0:
            out[: T - l, i * C:(i + 1) * C] = x[l:]
        else:
            out[-l:, i * C:(i + 1) * C] = x[: T + l]
    return out


class Stats:
    """Summed sufficient statistics for a backward decoder, kept per subject so CV can subtract folds."""

    def __init__(self, lags, target="att"):
        self.lags = lags
        self.target = target

    def subject(self, trials):
        XtX = 0
        Xty = 0
        n = 0
        for tr in trials:
            X = lagged(tr["eeg"], self.lags)
            y = tr["env"][np.arange(len(tr["att"])), tr["att"]]
            XtX = XtX + (X.T @ X).astype(np.float64)
            Xty = Xty + (X.T @ y).astype(np.float64)
            n += len(y)
        return {"XtX": XtX, "Xty": Xty, "n": n}


def solve(stats_list, lam=None, weights=None, shrink="lw"):
    """Decoder from a list of per-subject stats. lam: relative ridge (fraction of mean eigenvalue)."""
    if weights is None:
        weights = [1.0] * len(stats_list)
    R = sum(w * s["XtX"] / s["n"] for w, s in zip(weights, stats_list)) / sum(weights)
    r = sum(w * s["Xty"] / s["n"] for w, s in zip(weights, stats_list)) / sum(weights)
    mu = np.trace(R) / len(R)
    R = (1 - lam) * R + lam * mu * np.eye(len(R))
    return np.linalg.solve(R, r)


def reconstruct(tr, w, lags):
    return lagged(tr["eeg"], lags) @ w


# ---------- causal decision rules ----------

def ew_corr_diff(rec, e, tau, delay):
    """Exponentially weighted correlation of rec with e[:, 0] and e[:, 1].
    Value at sample i uses data up to i + delay (delay in samples, the remaining lookahead).
    Returns rho1 - rho2 at each sample."""
    a = np.exp(-1.0 / tau)
    b, aa = [1 - a], [1, -a]
    f = lambda x: lfilter(b, aa, x)
    mr, m1, m2 = f(rec), f(e[:, 0]), f(e[:, 1])
    vr = f(rec * rec) - mr ** 2
    v1 = f(e[:, 0] ** 2) - m1 ** 2
    v2 = f(e[:, 1] ** 2) - m2 ** 2
    c1 = f(rec * e[:, 0]) - mr * m1
    c2 = f(rec * e[:, 1]) - mr * m2
    eps = 1e-9
    d = c1 / np.sqrt(np.maximum(vr * v1, eps)) - c2 / np.sqrt(np.maximum(vr * v2, eps))
    return shift_causal(d, delay)


def box_corr_diff(rec, e, W, delay):
    """Sliding boxcar Pearson correlation difference over the last W samples (growing at the start)."""
    def cs(x):
        return np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    T = len(rec)
    idx = np.arange(T)
    lo = np.maximum(0, idx - W + 1)
    n = idx - lo + 1
    def win(x):
        c = cs(x)
        return (c[idx + 1] - c[lo]) / n
    mr, m1, m2 = win(rec), win(e[:, 0]), win(e[:, 1])
    vr = win(rec * rec) - mr ** 2
    v1 = win(e[:, 0] ** 2) - m1 ** 2
    v2 = win(e[:, 1] ** 2) - m2 ** 2
    c1 = win(rec * e[:, 0]) - mr * m1
    c2 = win(rec * e[:, 1]) - mr * m2
    eps = 1e-9
    d = c1 / np.sqrt(np.maximum(vr * v1, eps)) - c2 / np.sqrt(np.maximum(vr * v2, eps))
    return shift_causal(d, delay)


def shift_causal(d, delay):
    """d[i] was computed from data up to sample i. Use it for the label at i - delay (lookahead = delay)."""
    if delay <= 0:
        return np.concatenate([np.zeros(-delay), d[: len(d) + delay]]) if delay < 0 else d
    return np.concatenate([d[delay:], np.repeat(d[-1:], delay)])


@njit(cache=True)
def hysteresis(d, h):
    """Flip the decision only when d crosses +h or -h. Returns labels in {0, 1} (0 = stream 1)."""
    out = np.empty(len(d), np.int64)
    cur = 0 if d[0] >= 0 else 1
    for i, v in enumerate(d):
        if cur == 1 and v > h:
            cur = 0
        elif cur == 0 and v < -h:
            cur = 1
        out[i] = cur
    return out


# ---------- official metric (port of computeSwitchLatency.m) ----------

@njit(cache=True)
def _tau(seg_old, seg_new, isnew_ext, lo, N, n_sus):
    n = len(seg_old)
    score = np.empty(n, np.int64)
    acc = 0
    for i in range(n):
        score[i] = acc
        acc += seg_old[i]
    s = 0
    for i in range(n - 1, -1, -1):
        s += seg_new[i]
        score[i] += s
    sufarg = np.empty(n, np.int64)
    sufarg[n - 1] = n - 1
    for i in range(n - 2, -1, -1):
        sufarg[i] = i if score[i] >= score[sufarg[i + 1]] else sufarg[i + 1]
    m = len(isnew_ext)
    run = np.zeros(m + 1, np.int64)
    for i in range(m - 1, -1, -1):
        if isnew_ext[i]:
            run[i] = run[i + 1] + 1
    lower = 0
    while lower < n:
        c = sufarg[lower]
        if lo + c + n_sus <= N and run[c] >= n_sus:
            return c
        lower = c + 1
    return -1


def switch_latency(dec, att, switches, fs, search=100.0, sustain=0.5, tau0=60.0):
    n_s = int(round(search * fs))
    n_sus = max(1, int(round(sustain * fs)))
    N = len(dec)
    ells = []
    for i0 in switches:
        new, old = att[i0], att[i0 - 1]
        lo, hi = i0, min(N - 1, i0 + n_s)
        seg = dec[lo:hi + 1]
        ext = min(N, lo + len(seg) + n_sus - 1)
        c = _tau((seg == old).astype(np.int64), (seg == new).astype(np.int64), dec[lo:ext] == new, lo, N, n_sus)
        ells.append(0.0 if c < 0 else np.exp(-(c / fs) / tau0))
    return ells


def switch_latency_py(dec, att, switches, fs, search=100.0, sustain=0.5, tau0=60.0):
    n_s = int(round(search * fs))
    n_sus = max(1, int(round(sustain * fs)))
    N = len(dec)
    ells = []
    for i0 in switches:
        new, old = att[i0], att[i0 - 1]
        lo, hi = i0, min(N - 1, i0 + n_s)
        seg = dec[lo:hi + 1]
        n = len(seg)
        pre = np.concatenate([[0], np.cumsum(seg == old)])
        suf = np.cumsum((seg == new)[::-1])[::-1]
        score = pre[:n] + suf
        # sufArg(i): argmax of score[i:] with ties to the lowest index
        sufarg = np.empty(n, int)
        sufarg[-1] = n - 1
        for i in range(n - 2, -1, -1):
            sufarg[i] = i if score[i] >= score[sufarg[i + 1]] else sufarg[i + 1]
        ext = min(N, lo + n + n_sus - 1)
        isnew = dec[lo:ext] == new
        run = np.zeros(len(isnew) + 1, int)
        for i in range(len(isnew) - 1, -1, -1):
            if isnew[i]:
                run[i] = run[i + 1] + 1
        tau = None
        lower = 0
        while lower < n:
            c = sufarg[lower]
            if lo + c + n_sus <= N and run[c] >= n_sus:
                tau = c
                break
            lower = c + 1
        ells.append(0.0 if tau is None else np.exp(-(tau / fs) / tau0))
    return ells


def score_subject(decs, atts, fs):
    """decs, atts: lists of per-trial arrays. Returns (acc, L) for one subject. Switch search is clipped to the trial."""
    c = sum((d == a).sum() for d, a in zip(decs, atts))
    T = sum(len(a) for a in atts)
    ells = []
    for d, a in zip(decs, atts):
        sw = np.nonzero(np.diff(a) != 0)[0] + 1
        ells += switch_latency(d, a, sw, fs)
    L = float(np.median(ells)) if ells else np.nan
    return c / T, L


def make_switches(T, fs, rng, min_seg=20.0, max_seg=100.0):
    """Random switch schedule: segment lengths uniform in [min_seg, max_seg] s. Returns a {0,1} swap flag per sample."""
    flag = np.zeros(T, bool)
    t, cur = 0, False
    while t < T:
        L = int(rng.uniform(min_seg, max_seg) * fs)
        flag[t:t + L] = cur
        t += L
        cur = not cur
    return flag


@njit(cache=True)
def _hmm_forward(llr, p):
    """Two-state forward filter in log-odds. llr[k] = log p(obs_k | stream 1) - log p(obs_k | stream 2)."""
    out = np.empty(len(llr))
    l = 0.0
    lp, lq = np.log(p), np.log(1 - p)
    for k in range(len(llr)):
        # prior log-odds after a possible switch
        a = np.logaddexp(lq + l, lp)
        b = np.logaddexp(lp + l, lq)
        l = a - b + llr[k]
        out[k] = l
    return out


def multi(fn, rec, e, param, delay, wk=None):
    """Apply a correlation-difference function per component (rec [T, K], e [T, 2, K]) and sum with weights wk."""
    if rec.ndim == 1:
        return fn(rec, e, param, delay)
    if wk is None:
        wk = np.ones(rec.shape[1])
    return sum(w * fn(rec[:, k], e[:, :, k], param, delay) for k, w in enumerate(wk) if w != 0)


def hmm_rule(rec, e, W, hop, beta, p, delay, wk=None):
    """Window correlation differences every `hop` samples over the last W samples, scaled to LLRs by beta,
    filtered by a two-state HMM with switch probability p per hop. Returns labels per sample."""
    d = multi(box_corr_diff, rec, e, W, 0, wk)  # d[i] uses data up to i
    T = len(d)
    ends = np.arange(min(W, T) - 1, T, hop)
    lo = _hmm_forward(beta * d[ends], p)
    # value at window end i applies to samples from i - delay on, until the next update
    lab = np.empty(T, np.int64)
    first = 0 if lo[0] >= 0 else 1
    lab[:] = first
    starts = np.maximum(ends - delay, 0)
    for k in range(len(ends)):
        s = starts[k]
        e_ = starts[k + 1] if k + 1 < len(ends) else T
        lab[s:e_] = 0 if lo[k] >= 0 else 1
    return lab


def adaptive_rx(X, Cxx, B, rho, lam, adapt, step, n0):
    """Causal within-trial adaptation of the EEG-side covariance of a CCA/backward decoder.
    Rows [u, u + step) are projected with a decoder whose covariance blends the training Cxx with the trial's own
    covariance of rows [0, u). Row i reads EEG up to i + maxlag, so no extra lookahead is used."""
    T = len(X)
    out = np.zeros((T, B.shape[1]))
    S = np.zeros_like(Cxx)
    W = np.linalg.solve(Cxx, B) / np.maximum(rho, 1e-9)
    for u in range(0, T, step):
        if u > 0:
            Xp = X[u - step:u].astype(np.float64)
            S += Xp.T @ Xp
            Ct = S / u
            Ct = (1 - lam) * Ct + lam * np.trace(Ct) / len(Ct) * np.eye(len(Ct))
            a = adapt * u / (u + n0)
            W = np.linalg.solve((1 - a) * Cxx + a * Ct, B) / np.maximum(rho, 1e-9)
        out[u:u + step] = X[u:u + step] @ W
    return out


def stimfeat(env, onset=False):
    """Stimulus features for one stream: the envelope, plus optionally its half-wave rectified derivative (z-scored)."""
    env = np.asarray(env, np.float32)
    if not onset:
        return env[:, None]
    # fixed affine scaling (training-set mean 0.25, sd 0.46) keeps this causal given the per-trial z-scored envelope
    d = (np.maximum(np.diff(env, prepend=env[:1]), 0) - 0.25) / 0.46
    return np.stack([env, d.astype(np.float32)], 1)


class EWCorr:
    """Streaming exponentially weighted correlation difference per component (state carried across segments)."""

    def __init__(self, tau, K):
        a = np.exp(-1.0 / tau)
        self.b, self.a = np.array([1 - a]), np.array([1, -a])
        self.zi = np.zeros((8, K, 1))

    def step(self, rx, ry):
        """rx [n, K], ry [n, 2, K] -> per-row sum over components of corr(rx, ry1) - corr(rx, ry2), using rows up to each row."""
        sig = [rx, ry[:, 0], ry[:, 1], rx * rx, ry[:, 0] ** 2, ry[:, 1] ** 2, rx * ry[:, 0], rx * ry[:, 1]]
        out = []
        for i, x in enumerate(sig):
            y, z = lfilter(self.b, self.a, x.T, axis=1, zi=self.zi[i])
            self.zi[i] = z
            out.append(y.T)
        mr, m1, m2, rr, e1, e2, c1, c2 = out
        vr, v1, v2 = rr - mr ** 2, e1 - m1 ** 2, e2 - m2 ** 2
        eps = 1e-9
        d = (c1 - mr * m1) / np.sqrt(np.maximum(vr * v1, eps)) - (c2 - mr * m2) / np.sqrt(np.maximum(vr * v2, eps))
        return d.sum(1)


def adaptive_selflabel(X, F, Cxx, Cxy, V, lam, ax, axy, step, n0, tau):
    """Causal within-trial adaptation of a CCA decoder's EEG side.
    X [T, D] lagged EEG, F [T, 2, Dy] lagged stimulus features of both streams. Every `step` rows the EEG covariance
    (weight ax) and the EEG-stimulus cross-covariance (weight axy, using the stream the decoder itself chose for each
    past row, no labels) are blended with the training statistics and the EEG filters are refit; V stays fixed.
    Returns rx [T, K], ry [T, 2, K]. A row's choice uses only rows up to it, so no extra lookahead is used."""
    T = len(X)
    K = V.shape[1]
    ry = np.einsum("tsd,dk->tsk", F, V)
    rx = np.zeros((T, K))
    Sxx = np.zeros_like(Cxx)
    Sxy = np.zeros_like(Cxy)
    W = np.linalg.solve(Cxx, Cxy @ V)
    ew = EWCorr(tau, K)
    dprev = None
    for u in range(0, T, step):
        if u > 0:
            Xp = X[u - step:u].astype(np.float64)
            pick = (dprev < 0).astype(int)  # 0 = stream 1
            Yp = F[np.arange(u - step, u), pick].astype(np.float64)
            Sxx += Xp.T @ Xp
            Sxy += Xp.T @ Yp
            r = u / (u + n0)
            Ct = Sxx / u
            Ct = (1 - lam) * Ct + lam * np.trace(Ct) / len(Ct) * np.eye(len(Ct))
            Ca = (1 - ax * r) * Cxx + ax * r * Ct
            Ba = (1 - axy * r) * Cxy + axy * r * (Sxy / u)
            W = np.linalg.solve(Ca, Ba @ V)
        seg = slice(u, min(T, u + step))
        rx[seg] = X[seg] @ W
        dprev = ew.step(rx[seg], ry[seg])
    return rx, ry
