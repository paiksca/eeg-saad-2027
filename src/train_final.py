"""Train the final CCA model on the chosen training datasets and save it with its decision rule.
Usage: train_final.py <out.pkl> --rule '{"kind": "box", "W": 20}' [--exclude AVGCAAD2024] [--K 4] [--lam 0.1] [--lamy 0.01] [--maxlag 13] [--envlag 16]"""
import argparse
import json
import os
import pickle

import numpy as np

import lib
import model

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--rule", required=True)
ap.add_argument("--exclude", default="")
ap.add_argument("--K", type=int, default=4)
ap.add_argument("--lam", type=float, default=0.1)
ap.add_argument("--lamy", type=float, default=0.01)
ap.add_argument("--maxlag", type=int, default=13)
ap.add_argument("--envlag", type=int, default=32)
ap.add_argument("--onset", action="store_true")
ap.add_argument("--wkfile", default="", help="component weights (the ALL entry of a wlearn.py JSON)")
ap.add_argument("--adapt", type=float, default=0.0)
ap.add_argument("--update", type=float, default=10.0)
ap.add_argument("--n0", type=float, default=60.0)
args = ap.parse_args()
lags = list(range(0, args.maxlag + 1))
elags = list(range(-args.envlag, 1))
dsets = [d for d in lib.DATASETS if d not in args.exclude.split(",") and lib.subject_files(d)]
stats, keys = [], []
for ds in dsets:
    for f in lib.subject_files(ds):
        s = {"xx": 0, "yy": 0, "xy": 0, "n": 0}
        for tr in lib.load_subject(f):
            X = lib.lagged(tr["eeg"], lags)
            Y = lib.lagged(lib.stimfeat(tr["env"][np.arange(len(tr["att"])), tr["att"]], args.onset), elags)
            s["xx"] = s["xx"] + (X.T @ X).astype(np.float64)
            s["yy"] = s["yy"] + (Y.T @ Y).astype(np.float64)
            s["xy"] = s["xy"] + (X.T @ Y).astype(np.float64)
            s["n"] += len(Y)
        stats.append(s)
        keys.append(ds)
cnt = {d: keys.count(d) for d in dsets}
Wx, V, rho, Cxx, Cxy = model.fit_cca(stats, [1.0 / cnt[d] for d in keys], args.lam, args.lamy, args.K)
m = {"Wx": Wx, "V": V, "rho": rho, "lags": lags, "elags": elags, "rule": json.loads(args.rule),
     "wk": json.load(open(args.wkfile))["ALL"] if args.wkfile else None, "onset": args.onset, "adapt": args.adapt, "update": args.update, "n0": args.n0, "lam": args.lam,
     "Cxx": Cxx if args.adapt > 0 else None, "Cxy": Cxy if args.adapt > 0 else None,
     "train": dsets, "n_subjects": len(keys), "args": vars(args)}
pickle.dump(m, open(args.out, "wb"))
print("trained on", cnt, "rho", np.round(rho, 3), "lookahead (s):", max(lags) / lib.FS, "+ rule delay", (lib.FS - max(lags)) / lib.FS)
