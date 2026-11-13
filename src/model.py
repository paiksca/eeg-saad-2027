"""Final model: CCA decoder trained on all training datasets plus a causal decision rule, and per-trial inference at 128 Hz.

Inference for one trial uses only that trial's EEG and envelopes. Lookahead: the decoder reads EEG up to maxlag samples
after the envelope sample it scores, and the decision for a label sample at time t reads data up to t + 1 s in total."""
import json
import os
import pickle

import numpy as np
from scipy.linalg import eigh

import lib
import nnfwd

OUT_FS = 128


def preprocess_trial(eeg, env, mask):
    """Same per-trial preprocessing as training: CAR over present channels, z-score per channel, z-score envelopes."""
    x = eeg.astype(np.float64).copy()
    x[:, mask] -= x[:, mask].mean(1, keepdims=True)
    sd = x.std(0)
    sd[sd == 0] = 1
    x = (x - x.mean(0)) / sd
    e = env.astype(np.float64)
    e = (e - e.mean(0)) / np.where(e.std(0) == 0, 1, e.std(0))
    return x, e


def fit_cca(stats_list, w, lam, lamy, K):
    agg = {m: sum(wi * s[m] / s["n"] for wi, s in zip(w, stats_list)) / sum(w) for m in ("xx", "yy", "xy")}
    Cxx, Cyy, Cxy = agg["xx"], agg["yy"], agg["xy"]
    Cxx = (1 - lam) * Cxx + lam * np.trace(Cxx) / len(Cxx) * np.eye(len(Cxx))
    Cyy = (1 - lamy) * Cyy + lamy * np.trace(Cyy) / len(Cyy) * np.eye(len(Cyy))
    ev, V = eigh(Cxy.T @ np.linalg.solve(Cxx, Cxy), Cyy)
    order = np.argsort(ev)[::-1][:K]
    V = V[:, order]
    rho = np.sqrt(np.maximum(ev[order], 0))
    Wx = np.linalg.solve(Cxx, Cxy @ V) / np.maximum(rho, 1e-9)
    return Wx, V, rho, Cxx, Cxy


def components(x, e, m):
    """CCA component signals. With m["adapt"] > 0 the EEG filters are refit every m["update"] s from the trial's own
    past EEG covariance (causal, no labels), as lib.adaptive_rx."""
    X = lib.lagged(x, m["lags"])
    if m.get("adapt", 0) > 0:
        rx = lib.adaptive_rx(X, m["Cxx"], m["Cxy"] @ m["V"], m["rho"], m["lam"], m["adapt"],
                             int(m["update"] * lib.FS), m["n0"] * lib.FS)
    else:
        rx = X @ m["Wx"]
    onset = m.get("onset", False)
    ry = np.stack([lib.lagged(lib.stimfeat(e[:, j], onset), m["elags"]) @ m["V"] for j in range(2)], 1)
    for nn in m.get("nn") or []:  # neural encoders (nnfwd.py) add components after the CCA ones
        rx = np.concatenate([rx, nnfwd.eeg(nn, x)], 1)
        ry = np.concatenate([ry, np.stack([nnfwd.env(nn, lib.stimfeat(e[:, j], True)) for j in range(2)], 1)], 2)
    return rx, ry


def decide(rx, ry, m):
    """Labels at the model rate (32 Hz): 0 = envelope 1 attended, 1 = envelope 2."""
    delay = lib.FS - max(m["lags"])
    r = m["rule"]
    wk = np.asarray(m["wk"]) if m.get("wk") is not None else np.ones(rx.shape[1])
    if r["kind"] == "box":
        return (lib.multi(lib.box_corr_diff, rx, ry, int(r["W"] * lib.FS), delay, wk) < 0).astype(np.int64)
    if r["kind"] == "ew":
        return (lib.multi(lib.ew_corr_diff, rx, ry, r["tau"] * lib.FS, delay, wk) < 0).astype(np.int64)
    if r["kind"] == "hmm":
        return lib.hmm_rule(rx, ry, int(r["W"] * lib.FS), int(r["hop"] * lib.FS), r["beta"], r["p"], delay, wk)
    raise ValueError(r)


def to_128(lab32, n128):
    """Zero-order hold onto the 128 Hz grid. Label sample j (time j/128) takes the 32 Hz decision floor(j/4),
    whose data ends at floor(j/4)/32 + 1 s <= j/128 + 1 s, so the hold adds no lookahead."""
    j = np.arange(n128)
    return lab32[np.minimum(j // (OUT_FS // lib.FS), len(lab32) - 1)]


def predict_trial(eeg, env, mask, m, n128=None):
    x, e = preprocess_trial(eeg, env, mask)
    rx, ry = components(x, e, m)
    lab = decide(rx, ry, m)
    return to_128(lab, n128 if n128 is not None else len(lab) * (OUT_FS // lib.FS))
