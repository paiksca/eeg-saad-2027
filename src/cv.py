"""Leave-one-dataset-out CV of the linear backward decoder. Saves held-out reconstructions for decision-rule tuning.
Usage: cv.py <tag> [--maxlag 13] [--lam 0.1,0.01] [--minlag 0] [--weight subject|dataset|sample] [--datasets A,B]"""
import argparse
import os
import pickle
import time

import numpy as np

import lib

ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("--maxlag", type=int, default=13)
ap.add_argument("--minlag", type=int, default=0)
ap.add_argument("--lam", default="0.3,0.1,0.03,0.01,0.001")
ap.add_argument("--weight", default="dataset")
ap.add_argument("--datasets", default=",".join(lib.DATASETS))
ap.add_argument("--nocar", action="store_true")
args = ap.parse_args()
lags = list(range(args.minlag, args.maxlag + 1))
lams = [float(x) for x in args.lam.split(",")]
dsets = [d for d in args.datasets.split(",") if lib.subject_files(d)]

t0 = time.time()
S = lib.Stats(lags)
data, stats = {}, {}
for ds in dsets:
    for f in lib.subject_files(ds):
        key = (ds, os.path.basename(f)[:-4])
        trials = lib.load_subject(f, car=not args.nocar)
        data[key] = trials
        stats[key] = S.subject(trials)
print(f"loaded {len(data)} subjects from {dsets} in {time.time() - t0:.0f}s", flush=True)


def weights(keys):
    if args.weight == "subject":
        return [1.0] * len(keys)
    if args.weight == "sample":
        return [stats[k]["n"] for k in keys]
    cnt = {}
    for k in keys:
        cnt[k[0]] = cnt.get(k[0], 0) + 1
    return [1.0 / cnt[k[0]] for k in keys]


out = {"lags": lags, "lams": lams, "rec": {}}
for held in dsets:
    tr_keys = [k for k in data if k[0] != held]
    w = weights(tr_keys)
    for lam in lams:
        dec = lib.solve([stats[k] for k in tr_keys], lam=lam, weights=w)
        accs = []
        for k in [k for k in data if k[0] == held]:
            recs = []
            for tr in data[k]:
                r = lib.reconstruct(tr, dec, lags)
                recs.append(r.astype(np.float32))
            out["rec"][(lam,) + k] = recs
            # quick check: whole-trial correlation decision accuracy and 30 s window accuracy
            c30 = []
            for tr, r in zip(data[k], recs):
                W = 30 * lib.FS
                for s in range(0, len(r) - W + 1, W):
                    e = tr["env"][s:s + W]
                    cc = [np.corrcoef(r[s:s + W], e[:, j])[0, 1] for j in range(2)]
                    c30.append(int(np.argmax(cc) == tr["att"][s]))
            accs.append(np.mean(c30))
        print(f"held {held:22s} lam {lam:<6} 30s-acc {np.mean(accs):.4f} (n subj {len(accs)})", flush=True)
for k, trials in data.items():
    out.setdefault("env", {})[k] = [tr["env"].astype(np.float32) for tr in trials]
    out.setdefault("att", {})[k] = [tr["att"].astype(np.int8) for tr in trials]
os.makedirs(os.path.join(lib.ROOT, "cache"), exist_ok=True)
with open(os.path.join(lib.ROOT, "cache", f"rec_{args.tag}.pkl"), "wb") as f:
    pickle.dump(out, f)
print(f"done in {time.time() - t0:.0f}s", flush=True)
