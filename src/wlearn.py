"""Learn CCA component weights (LDA on signed per-component correlation differences) from cached LODO outputs.
For each held-out dataset, the weights come from the other datasets' cached outputs only. Writes a JSON
{dataset: [w1..wK], "ALL": [...]} for rules.py --wkfile.
Usage: wlearn.py <cca cache tag> <tau s> <out.json> [--shrink 0.1]"""
import json
import os
import pickle
import sys

import numpy as np

import lib

tag, tau, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
shrink = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
D = pickle.load(open(os.path.join(lib.ROOT, "cache", f"{tag}.pkl"), "rb"))
delay = lib.FS - max(D["lags"])
feats = {}
for k, lst in D["comp"].items():
    rows = []
    for (rx, ry), a in zip(lst, D["att"][k]):
        rx, ry = rx.astype(np.float32), ry.astype(np.float32)
        d = np.stack([lib.ew_corr_diff(rx[:, j], ry[:, :, j], tau * lib.FS, delay) for j in range(rx.shape[1])], 1)
        sgn = 1 - 2 * a.astype(np.float64)  # +1 if stream 1 attended
        idx = np.arange(int(tau * lib.FS), len(a), lib.FS)  # one sample per second after warm-up
        rows.append(d[idx] * sgn[idx, None])
    feats.setdefault(k[0], []).append(np.concatenate(rows))


def lda(dsets):
    mus, covs = [], []
    for ds in dsets:
        f = np.concatenate(feats[ds])
        mus.append(f.mean(0))
        covs.append(np.cov(f.T))
    mu, C = np.mean(mus, 0), np.mean(covs, 0)
    C = (1 - shrink) * C + shrink * np.trace(C) / len(C) * np.eye(len(C))
    w = np.linalg.solve(C, mu)
    return (w / np.abs(w).sum() * len(w)).tolist()


res = {ds: lda([d for d in feats if d != ds]) for ds in feats}
res["ALL"] = lda(list(feats))
for k, v in res.items():
    print(f"{k:22s}", np.round(v, 2))
json.dump(res, open(out, "w"))
