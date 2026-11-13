"""Leave-one-dataset-out CV of a CCA decoder: lagged EEG (post-stimulus lags) against lagged envelope (past lags).
Saves per-trial component signals rx [T, K] and ry [T, 2, K] for decision-rule tuning.
Usage: cv_cca.py <tag> [--maxlag 13] [--envlag 16] [--lam 0.1] [--K 8]"""
import argparse
import os
import pickle
import time

import numpy as np
from scipy.linalg import eigh

import lib

ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("--maxlag", type=int, default=13)
ap.add_argument("--envlag", type=int, default=16)
ap.add_argument("--lam", type=float, default=0.1)
ap.add_argument("--lamy", type=float, default=0.01)
ap.add_argument("--K", type=int, default=8)
ap.add_argument("--adapt", type=float, default=0.0, help="weight of the test trial's own EEG covariance (whole trial, upper bound)")
ap.add_argument("--update", type=float, default=0.0, help="causal adaptation: refit the EEG covariance every this many seconds from the trial so far")
ap.add_argument("--n0", type=float, default=60.0, help="causal adaptation ramp: weight adapt * n / (n + n0 seconds)")
ap.add_argument("--onset", action="store_true", help="add the half-wave rectified envelope derivative as a second stimulus feature")
ap.add_argument("--axy", type=float, default=-1, help="self-labeled cross-covariance weight (enables adaptive_selflabel)")
ap.add_argument("--sltau", type=float, default=10.0)
ap.add_argument("--weight", default="dataset", help="dataset: each dataset weighs the same; subject: each subject")
ap.add_argument("--drop", default="", help="comma list of channel labels to zero (e.g. frontopolar)")
ap.add_argument("--datasets", default=",".join(lib.DATASETS))
args = ap.parse_args()
lags = list(range(0, args.maxlag + 1))
elags = list(range(-args.envlag, 1))  # envelope at t - m (past), as lagged() takes x(t + l)
dsets = [d for d in args.datasets.split(",") if lib.subject_files(d)]

t0 = time.time()
data, stats = {}, {}
for ds in dsets:
    for f in lib.subject_files(ds):
        key = (ds, os.path.basename(f)[:-4])
        trials = lib.load_subject(f)
        if args.drop:
            from predict_cnd import CH58
            idx = [CH58.index(c) for c in args.drop.split(",")]
            for tr in trials:
                tr["eeg"][:, idx] = 0
        data[key] = trials
        s = {"xx": 0, "yy": 0, "xy": 0, "n": 0}
        for tr in trials:
            X = lib.lagged(tr["eeg"], lags)
            y = tr["env"][np.arange(len(tr["att"])), tr["att"]]
            Y = lib.lagged(lib.stimfeat(y, args.onset), elags)
            s["xx"] = s["xx"] + (X.T @ X).astype(np.float64)
            s["yy"] = s["yy"] + (Y.T @ Y).astype(np.float64)
            s["xy"] = s["xy"] + (X.T @ Y).astype(np.float64)
            s["n"] += len(y)
        stats[key] = s
print(f"loaded {len(data)} subjects in {time.time() - t0:.0f}s", flush=True)


def fit(keys):
    cnt = {}
    for k in keys:
        cnt[k[0]] = cnt.get(k[0], 0) + 1
    w = [1.0 / cnt[k[0]] if args.weight == "dataset" else 1.0 for k in keys]
    agg = {m: sum(wi * stats[k][m] / stats[k]["n"] for wi, k in zip(w, keys)) / sum(w) for m in ("xx", "yy", "xy")}
    Cxx, Cyy, Cxy = agg["xx"], agg["yy"], agg["xy"]
    Cxx = (1 - args.lam) * Cxx + args.lam * np.trace(Cxx) / len(Cxx) * np.eye(len(Cxx))
    Cyy = (1 - args.lamy) * Cyy + args.lamy * np.trace(Cyy) / len(Cyy) * np.eye(len(Cyy))
    # generalized eigenproblem on the smaller (envelope) side
    M = Cxy.T @ np.linalg.solve(Cxx, Cxy)
    ev, V = eigh(M, Cyy)
    order = np.argsort(ev)[::-1][: args.K]
    V = V[:, order]
    rho = np.sqrt(np.maximum(ev[order], 0))
    Wx = np.linalg.solve(Cxx, Cxy @ V) / np.maximum(rho, 1e-9)
    return Wx, V, rho, Cxx, Cxy


out = {"lags": lags, "elags": elags, "comp": {}, "rho": {}}
for held in dsets:
    tr_keys = [k for k in data if k[0] != held]
    Wx, V, rho, Cxx, Cxy = fit(tr_keys)
    out["rho"][held] = rho
    print(held, "train canonical correlations", np.round(rho, 3), flush=True)
    for k in [k for k in data if k[0] == held]:
        lst = []
        for tr in data[k]:
            X = lib.lagged(tr["eeg"], lags)
            if args.axy >= 0:
                F = np.stack([lib.lagged(lib.stimfeat(tr["env"][:, j], args.onset), elags) for j in range(2)], 1)
                rx, ry = lib.adaptive_selflabel(X, F, Cxx, Cxy, V, args.lam, args.adapt, args.axy, int(args.update * lib.FS),
                                                args.n0 * lib.FS, args.sltau * lib.FS)
                lst.append((rx.astype(np.float16), ry.astype(np.float16)))
                continue
            if args.adapt > 0 and args.update > 0:
                rx = lib.adaptive_rx(X, Cxx, Cxy @ V, rho, args.lam, args.adapt, int(args.update * lib.FS), args.n0 * lib.FS)
            elif args.adapt > 0:
                Ct = X.T @ X / len(X)
                Ct = (1 - args.lam) * Ct + args.lam * np.trace(Ct) / len(Ct) * np.eye(len(Ct))
                Ca = (1 - args.adapt) * Cxx + args.adapt * Ct
                rx = X @ (np.linalg.solve(Ca, Cxy @ V) / np.maximum(rho, 1e-9))
            else:
                rx = X @ Wx
            ry = np.stack([lib.lagged(lib.stimfeat(tr["env"][:, j], args.onset), elags) @ V for j in range(2)], 1)
            lst.append((rx.astype(np.float16), ry.astype(np.float16)))  # float16 keeps caches small
        out["comp"][k] = lst
out["att"] = {k: [tr["att"].astype(np.int8) for tr in v] for k, v in data.items()}
with open(os.path.join(lib.ROOT, "cache", f"cca_{args.tag}.pkl"), "wb") as f:
    pickle.dump(out, f)
print(f"done in {time.time() - t0:.0f}s", flush=True)
