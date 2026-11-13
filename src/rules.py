"""Tune causal decision rules on held-out reconstructions with simulated in-trial attention switches.
Usage: rules.py <tag> [--lam 0.1] [--seg 30,120] [--seeds 3] [--grid default]
Switches are simulated by swapping the two envelopes from each switch onward, which flips the attended stream index."""
import argparse
import itertools
import json
import os
import pickle

import numpy as np

import lib

ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("--lam", type=float, default=None)
ap.add_argument("--seg", default="30,120")
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--rules", default="box,ew,ewh")
ap.add_argument("--out", default=None)
ap.add_argument("--K", type=int, default=0)
ap.add_argument("--betas", default="2,5,10,20")
ap.add_argument("--ps", default="0.002,0.01,0.05")
ap.add_argument("--hmmW", default="1,2")
ap.add_argument("--wk", default="eq")
ap.add_argument("--wkfile", default="", help="JSON of per-held-out-dataset component weights from wlearn.py")
ap.add_argument("--delay-shift", type=int, default=0, help="use this many samples less lookahead in the decision rule")
args = ap.parse_args()
ap2 = None
if args.tag.startswith("cca_"):
    D = pickle.load(open(os.path.join(lib.ROOT, "cache", f"{args.tag}.pkl"), "rb"))
    K = D["comp"][next(iter(D["comp"]))][0][0].shape[1]
    kuse = args.K or K
    C = {"lags": D["lags"], "lams": [0.0], "rec": {}, "env": {}, "att": D["att"]}
    for k, lst in D["comp"].items():
        C["rec"][(0.0,) + k] = [rx[:, :kuse].astype(np.float32) for rx, ry in lst]
        C["env"][k] = [ry[:, :, :kuse].astype(np.float32) for rx, ry in lst]
    WK = np.ones(kuse) if args.wk == "eq" else (np.array([float(x) for x in args.wk.split(",")]) if "," in args.wk else
                                                 np.mean(list(D["rho"].values()), 0)[:kuse])
else:
    C = pickle.load(open(os.path.join(lib.ROOT, "cache", f"rec_{args.tag}.pkl"), "rb"))
    WK = None
lags = C["lags"]
WKD = json.load(open(args.wkfile)) if args.wkfile else None
delay = lib.FS - max(lags) - args.delay_shift  # remaining lookahead after the decoder's post-stimulus lags
lam = args.lam if args.lam is not None else C["lams"][0]
smin, smax = [float(x) for x in args.seg.split(",")]
subs = [k for k in C["env"]]

# simulated trials: per subject a list of (rec, env_swapped, att_swapped)
sim = {}
for seed in range(args.seeds):
    rng = np.random.default_rng(1000 + seed)
    for k in subs:
        if (lam,) + k not in C["rec"]:
            continue
        lst = []
        for r, e, a in zip(C["rec"][(lam,) + k], C["env"][k], C["att"][k]):
            flag = lib.make_switches(len(a), lib.FS, rng, smin, smax)
            e2 = e.copy()
            e2[flag] = e2[flag][:, ::-1]  # works for [T, 2] and [T, 2, K]
            a2 = np.where(flag, 1 - a, a).astype(np.int64)
            lst.append((r, e2, a2))
        sim[(seed,) + k] = lst


def evaluate(fn):
    per = {}
    global WK
    for key, lst in sim.items():
        if WKD is not None:
            WK = np.array(WKD[key[1]])[:args.K or None]
        decs, atts = [], []
        for r, e, a in lst:
            decs.append(fn(r, e))
            atts.append(a)
        acc, L = lib.score_subject(decs, atts, lib.FS)
        per.setdefault(key[1], []).append((acc, L))
    res = {}
    for ds, v in per.items():
        v = np.array(v)
        A, L = np.nanmean(v[:, 0]), np.nanmean(v[:, 1])
        res[ds] = (A, L, 2 * A * L / (A + L))
    return res


grids = []
RULES = args.rules.split(",")
if "box" in RULES:
    for W in [1, 2, 5, 10, 15, 20, 30, 45, 60]:
        grids.append((f"box W={W}", lambda r, e, W=W: (lib.multi(lib.box_corr_diff, r, e, int(W * lib.FS), delay, WK) < 0).astype(np.int64)))
if "ew" in RULES:
    for tau in [2, 3.5, 5, 7, 10, 15]:
        grids.append((f"ew tau={tau}", lambda r, e, tau=tau: (lib.multi(lib.ew_corr_diff, r, e, tau * lib.FS, delay, WK) < 0).astype(np.int64)))
if "ewmix" in RULES:
    for t1, t2, w2 in [(3.5, 10, 1.0), (3.5, 15, 1.0), (5, 15, 0.5), (5, 20, 1.0), (7, 20, 0.5)]:
        grids.append((f"ewmix {t1}+{w2}*{t2}", lambda r, e, t1=t1, t2=t2, w2=w2:
                      (lib.multi(lib.ew_corr_diff, r, e, t1 * lib.FS, delay, WK) + w2 * lib.multi(lib.ew_corr_diff, r, e, t2 * lib.FS, delay, WK) < 0).astype(np.int64)))
if "ewh" in RULES:
    for tau, h in itertools.product([3, 5, 10, 15, 20], [0.02, 0.05, 0.1]):
        grids.append((f"ewh tau={tau} h={h}", lambda r, e, tau=tau, h=h: lib.hysteresis(lib.multi(lib.ew_corr_diff, r, e, tau * lib.FS, delay, WK), h)))

if "hmm" in RULES:
    for W, hop, beta, p in itertools.product([float(x) for x in args.hmmW.split(",")], [1], [float(x) for x in args.betas.split(",")], [float(x) for x in args.ps.split(",")]):
        if hop > W:
            continue
        grids.append((f"hmm W={W} hop={hop} b={beta} p={p}", lambda r, e, W=W, hop=hop, beta=beta, p=p:
                      lib.hmm_rule(r, e, int(W * lib.FS), int(hop * lib.FS), beta, p, delay, WK)))

rows = []
for name, fn in grids:
    res = evaluate(fn)
    H = np.mean([v[2] for v in res.values()])
    rows.append({"rule": name, "H_mean": H, **{ds: [round(x, 4) for x in v] for ds, v in res.items()}})
    print(f"{name:24s} H_mean {H:.4f}  " + "  ".join(f"{ds[:6]} A{v[0]:.3f} L{v[1]:.3f} H{v[2]:.3f}" for ds, v in sorted(res.items())), flush=True)
out = args.out or os.path.join(lib.ROOT, "logs", f"rules_{args.tag}_{args.rules.replace(',', '')}_K{args.K}_{args.wk}{os.path.basename(args.wkfile)[:-5] if args.wkfile else ""}_lam{lam}_seg{smin:g}-{smax:g}{f"_ds{args.delay_shift}" if args.delay_shift else ""}.json")
json.dump(rows, open(out, "w"), indent=1)
