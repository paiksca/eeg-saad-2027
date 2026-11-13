"""Leave-one-dataset-out CV shaped like the blind test sets: held-out trials are cut into pseudo-trials of 60 s
(DLAAD-like, 19 subjects x 30 trials in the test) and 300 s (NJU-like, 12 subjects x 10 trials), each z-scored on its own
with the within-trial adaptation restarted, and scored with the 2026-11-05 metric combined as on the Evaluation page.

  stats <ds> [feature args]            per-subject CCA statistics of one training dataset (whole-trial z-scoring, as training)
  prep <tag> --fold <ds> [args]        fit the fold's CCA without <ds> and save component signals of its pseudo-trials
  eval <tag> --rules ... [--wkfile]    simulate switches, apply decision rules, print and save the combined scores

Groups: "short" cuts trials into 60 s pieces (DTU's 50 s trials are used whole), "long" into 300 s pieces and keeps
remainders and whole trials of 120 s or more (DTU is not in this group)."""
import argparse
import itertools
import json
import os
import pickle
import sys
import time

import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402
import metric_k  # noqa: E402

W_LONG, W_SHORT = 0.5459, 0.4541          # Acc weights of NJUSUS2026 and DLAAD2021 on the Evaluation page
N_LONG, N_SHORT = 12, 19                  # test subjects per set, for L as the mean over subjects
SHORT, LONG, MIN_LONG = 60 * lib.FS, 300 * lib.FS, 120 * lib.FS
CACHE = os.path.join(lib.ROOT, "cache")


def feat_args(ap):
    ap.add_argument("--maxlag", type=int, default=13)
    ap.add_argument("--envlag", type=int, default=32)
    ap.add_argument("--onset", type=int, default=1)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--lamy", type=float, default=0.01)


def feat_name(a):
    return f"m{a.maxlag}e{a.envlag}o{a.onset}"


def load_raw(path):
    """Trials with CAR applied and invalid-label samples removed, not z-scored: list of (eeg [T, C], env [T, 2], att [T], mask)."""
    z = np.load(path)
    eeg_all, env_all, att_all, tr_all, mask = z["eeg"], z["env"], z["att"], z["trial"], z["chmask"]
    out = []
    for t in np.unique(tr_all):
        sel = tr_all == t
        x = eeg_all[sel].astype(np.float64)
        x[:, mask] -= x[:, mask].mean(1, keepdims=True)
        a = att_all[sel].astype(int) - 1
        e = env_all[sel].astype(np.float64)
        keep = a >= 0
        out.append((x[keep], e[keep], a[keep], mask))
    return out


def zs(x):
    sd = x.std(0)
    sd[sd == 0] = 1
    return (x - x.mean(0)) / sd


def pieces(T, group, ds):
    """Start and end samples of the pseudo-trials of one trial."""
    if group == "short":
        if T < SHORT:
            return [(0, T)] if T >= 40 * lib.FS else []
        return [(s, s + SHORT) for s in range(0, T - SHORT + 1, SHORT)]
    if ds == "DTU2018":
        return []
    out = [(s, s + LONG) for s in range(0, T - LONG + 1, LONG)]
    r0 = out[-1][1] if out else 0
    if T - r0 >= MIN_LONG:
        out.append((r0, T))
    return out


def cmd_stats(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    feat_args(ap)
    a = ap.parse_args(argv)
    lags, elags = list(range(a.maxlag + 1)), list(range(-a.envlag, 1))
    out = {}
    t0 = time.time()
    for f in lib.subject_files(a.ds):
        s = {"xx": 0, "yy": 0, "xy": 0, "n": 0}
        for tr in lib.load_subject(f):
            X = lib.lagged(tr["eeg"], lags)
            y = tr["env"][np.arange(len(tr["att"])), tr["att"]]
            Y = lib.lagged(lib.stimfeat(y, bool(a.onset)), elags)
            s["xx"] = s["xx"] + (X.T @ X).astype(np.float64)
            s["yy"] = s["yy"] + (Y.T @ Y).astype(np.float64)
            s["xy"] = s["xy"] + (X.T @ Y).astype(np.float64)
            s["n"] += len(y)
        out[os.path.basename(f)[:-4]] = s
    pickle.dump(out, open(os.path.join(CACHE, f"ts_stats_{feat_name(a)}_{a.ds}.pkl"), "wb"))
    print(a.ds, len(out), f"subjects in {time.time() - t0:.0f}s", flush=True)


def fit_fold(held, a, K):
    keys, stats = [], []
    for ds in lib.DATASETS:
        if ds == held:
            continue
        S = pickle.load(open(os.path.join(CACHE, f"ts_stats_{feat_name(a)}_{ds}.pkl"), "rb"))
        for k, s in S.items():
            keys.append(ds)
            stats.append(s)
    cnt = {d: keys.count(d) for d in set(keys)}
    w = [1.0 / cnt[d] for d in keys]
    agg = {m: sum(wi * s[m] / s["n"] for wi, s in zip(w, stats)) / sum(w) for m in ("xx", "yy", "xy")}
    Cxx, Cyy, Cxy = agg["xx"], agg["yy"], agg["xy"]
    Cxx = (1 - a.lam) * Cxx + a.lam * np.trace(Cxx) / len(Cxx) * np.eye(len(Cxx))
    Cyy = (1 - a.lamy) * Cyy + a.lamy * np.trace(Cyy) / len(Cyy) * np.eye(len(Cyy))
    ev, V = eigh(Cxy.T @ np.linalg.solve(Cxx, Cxy), Cyy)
    order = np.argsort(ev)[::-1][:K]
    V = V[:, order]
    rho = np.sqrt(np.maximum(ev[order], 0))
    return V, rho, Cxx, Cxy


def cmd_prep(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--fold", required=True)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--adapt", type=float, default=0.5)
    ap.add_argument("--update", type=float, default=10.0)
    ap.add_argument("--n0", type=float, default=60.0)
    ap.add_argument("--groups", default="short,long")
    feat_args(ap)
    a = ap.parse_args(argv)
    lags, elags = list(range(a.maxlag + 1)), list(range(-a.envlag, 1))
    t0 = time.time()
    V, rho, Cxx, Cxy = fit_fold(a.fold, a, a.K)
    B = Cxy @ V
    Wx = np.linalg.solve(Cxx, B) / np.maximum(rho, 1e-9)
    out = {"lags": lags, "elags": elags, "rho": rho, "args": vars(a), "comp": {}}
    for f in lib.subject_files(a.fold):
        sub = os.path.basename(f)[:-4]
        trials = load_raw(f)
        for g in a.groups.split(","):
            lst = []
            for x, e, att, mask in trials:
                for s0, s1 in pieces(len(att), g, a.fold):
                    xc, ec = zs(x[s0:s1]), zs(e[s0:s1])
                    X = lib.lagged(xc.astype(np.float32), lags)
                    if a.adapt > 0:
                        rx = lib.adaptive_rx(X, Cxx, B, rho, a.lam, a.adapt, int(a.update * lib.FS), a.n0 * lib.FS)
                    else:
                        rx = X @ Wx
                    ry = np.stack([lib.lagged(lib.stimfeat(ec[:, j], bool(a.onset)), elags) @ V for j in range(2)], 1)
                    lst.append((rx.astype(np.float16), ry.astype(np.float16), att[s0:s1].astype(np.int8)))
            out["comp"][(g, a.fold, sub)] = lst
        print(a.fold, sub, f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(out, open(os.path.join(CACHE, f"ts_{a.tag}_{a.fold}.pkl"), "wb"))
    print("done", a.fold, f"{time.time() - t0:.0f}s", flush=True)


# ---------- evaluation ----------

SCHEDULES = {  # per group: ("one", lo frac, hi frac) = one switch at U[lo, hi] x length; ("seg", lo s, hi s) = segments
    "sparse": {"short": ("one", 0.25, 0.75), "long": ("one", 0.25, 0.75)},
    "medium": {"short": ("seg", 15, 45), "long": ("seg", 60, 180)},
    "dense": {"short": ("seg", 10, 30), "long": ("seg", 30, 120)},
}


def flags(T, sch, rng):
    f = np.zeros(T, bool)
    start = rng.random() < 0.5
    if sch[0] == "one":
        i = int(rng.uniform(sch[1], sch[2]) * T)
        f[:i], f[i:] = start, not start
        return f
    t, cur = 0, start
    while t < T:
        L = int(rng.uniform(sch[1], sch[2]) * lib.FS)
        f[t:t + L] = cur
        t += L
        cur = not cur
    return f


def load_tag(tag, folds):
    C = {}
    for ds in folds:
        p = os.path.join(CACHE, f"ts_{tag}_{ds}.pkl")
        if os.path.exists(p):
            D = pickle.load(open(p, "rb"))
            C.update({k: v for k, v in D["comp"].items() if v})
    return C


def simulate(C, seeds, schedules):
    sim = {}
    for name in schedules:
        for seed in range(seeds):
            rng = np.random.default_rng(5000 + 97 * seed + list(SCHEDULES).index(name))
            for key in sorted(C):
                lst = []
                for rx, ry, att in C[key]:
                    fl = flags(len(att), SCHEDULES[name][key[0]], rng)
                    lst.append((fl, np.where(fl, 1 - att, att).astype(np.int64)))
                sim[(name, seed) + key] = lst
    return sim


def combine(per):
    """per: {ds: {group: (acc, L)}} -> (H per ds, pooled (A_long, L_long, A_short, L_short, A, L, H))."""
    hd = {}
    for ds, g in per.items():
        if "long" in g and "short" in g:
            A = W_LONG * g["long"][0] + W_SHORT * g["short"][0]
            L = (N_LONG * g["long"][1] + N_SHORT * g["short"][1]) / (N_LONG + N_SHORT)
        else:
            A, L = g["short"]
        hd[ds] = metric_k.h_kappa(A, L)
    al = np.mean([g["long"][0] for g in per.values() if "long" in g])
    ll = np.nanmean([g["long"][1] for g in per.values() if "long" in g])
    as_ = np.mean([g["short"][0] for g in per.values()])
    ls = np.nanmean([g["short"][1] for g in per.values()])
    A = W_LONG * al + W_SHORT * as_
    L = (N_LONG * ll + N_SHORT * ls) / (N_LONG + N_SHORT)
    return hd, (al, ll, as_, ls, A, L, metric_k.h_kappa(A, L))


def evaluate(C, sim, fn, wkd, kuse, seeds, schedules):
    """fn(rx [T, K] f32, ry [T, 2, K] f32, wk) -> labels. Returns {schedule: (hd, pooled)} and the mean over schedules."""
    res = {}
    cache32 = {}
    for name in schedules:
        acc = {}
        for seed in range(seeds):
            per = {}
            for key in sorted(C):
                g, ds, sub = key
                wk = np.asarray(wkd[ds])[:kuse] if wkd else np.ones(kuse)
                decs, atts = [], []
                for i, ((rx, ry, att), (fl, a2)) in enumerate(zip(C[key], sim[(name, seed) + key])):
                    if (key, i) not in cache32:
                        cache32[(key, i)] = (rx[:, :kuse].astype(np.float32), ry[:, :, :kuse].astype(np.float32))
                    r, e = cache32[(key, i)]
                    e2 = e.copy()
                    e2[fl] = e2[fl][:, ::-1]
                    decs.append(fn(r, e2, wk))
                    atts.append(a2)
                c = sum((d == a).sum() for d, a in zip(decs, atts)) / sum(len(a) for a in atts)
                L = metric_k.latency_subject(decs, atts, lib.FS)
                per.setdefault(ds, {}).setdefault(g, []).append((c, L))
            for ds, gg in per.items():
                for g, v in gg.items():
                    acc.setdefault(ds, {}).setdefault(g, []).append(tuple(np.nanmean(np.array(v), 0)))
        per_mean = {ds: {g: tuple(np.mean(np.array(v), 0)) for g, v in gg.items()} for ds, gg in acc.items()}
        seed_h = []
        for seed in range(seeds):
            hd_s, pooled_s = combine({ds: {g: v[seed] for g, v in gg.items()} for ds, gg in acc.items()})
            seed_h.append(pooled_s[-1])
        hd, pooled = combine(per_mean)
        res[name] = {"hd": hd, "pooled": pooled, "seed_H": seed_h}
    return res


def rule_fns(spec):
    """Rule specs 'ew:10', 'ewh:10:0.02', 'box:20', 'eww:10:3' (EW with a faster warm-up window for the first seconds)."""
    out = []
    for s in spec.split(";"):
        p = s.split(":")
        k = p[0]
        if k == "ew":
            for tau in [float(x) for x in p[1].split(",")]:
                out.append((f"ew tau={tau:g}", lambda r, e, wk, tau=tau, d=None: (lib.multi(lib.ew_corr_diff, r, e, tau * lib.FS, DELAY, wk) < 0).astype(np.int64)))
        elif k == "ewh":
            for tau, h in itertools.product([float(x) for x in p[1].split(",")], [float(x) for x in p[2].split(",")]):
                out.append((f"ewh tau={tau:g} h={h:g}", lambda r, e, wk, tau=tau, h=h: lib.hysteresis(lib.multi(lib.ew_corr_diff, r, e, tau * lib.FS, DELAY, wk), h)))
        elif k == "box":
            for W in [float(x) for x in p[1].split(",")]:
                out.append((f"box W={W:g}", lambda r, e, wk, W=W: (lib.multi(lib.box_corr_diff, r, e, int(W * lib.FS), DELAY, wk) < 0).astype(np.int64)))
    return out


DELAY = None


def cmd_eval(argv):
    global DELAY
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--rules", default="ew:10")
    ap.add_argument("--wkfile", default="logs/wk_onad2.json")
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--schedules", default="sparse,medium,dense")
    ap.add_argument("--folds", default=",".join(lib.DATASETS))
    ap.add_argument("--out", default="")
    ap.add_argument("--tag2", default="", help="second cache whose components are appended (ensemble)")
    ap.add_argument("--wkfile2", default="")
    ap.add_argument("--K2", type=int, default=6)
    ap.add_argument("--betas", default="1", help="weights of the second cache's components, relative to the first")
    a = ap.parse_args(argv)
    t0 = time.time()
    C = load_tag(a.tag, a.folds.split(","))
    D0 = pickle.load(open(os.path.join(CACHE, f"ts_{a.tag}_{next(iter(C))[1]}.pkl"), "rb"))
    DELAY = lib.FS - max(D0["lags"])
    del D0
    wkd = json.load(open(os.path.join(lib.ROOT, a.wkfile))) if a.wkfile else None
    Ktot = a.K
    if a.tag2:
        C2 = load_tag(a.tag2, a.folds.split(","))
        C = {k: [(np.concatenate([r1[:, :a.K], r2[:, :a.K2]], 1), np.concatenate([y1[:, :, :a.K], y2[:, :, :a.K2]], 2), t1)
                 for (r1, y1, t1), (r2, y2, t2) in zip(v, C2[k])] for k, v in C.items()}
        del C2
        wk2 = json.load(open(os.path.join(lib.ROOT, a.wkfile2))) if a.wkfile2 else None
        Ktot = a.K + a.K2
    schedules = a.schedules.split(",")
    sim = simulate(C, a.seeds, schedules)
    out = a.out or os.path.join(lib.ROOT, "logs", f"ts_{a.tag}_K{a.K}_{os.path.basename(a.wkfile)[:-5] if a.wkfile else 'eq'}"
                                f"{'_' + a.tag2 if a.tag2 else ''}.json")
    rows = json.load(open(out)) if os.path.exists(out) else []
    variants = []
    for beta in ([float(b) for b in a.betas.split(",")] if a.tag2 else [None]):
        if beta is None:
            variants.append(("", wkd, a.K))
            continue
        w = {}
        for ds in {k[1] for k in C}:
            w1 = np.asarray(wkd[ds])[:a.K] if wkd else np.ones(a.K)
            w2 = np.asarray(wk2[ds])[:a.K2] if wk2 else np.ones(a.K2)
            w2 = w2 / np.abs(w2).sum() * a.K2
            w[ds] = np.concatenate([w1, beta * w2]).tolist()
        variants.append((f" +{a.tag2} b={beta:g}", w, Ktot))
    for (name0, fn), (suffix, wkv, kv) in itertools.product(rule_fns(a.rules), variants):
        name = name0 + suffix
        res = evaluate(C, sim, fn, wkv, kv, a.seeds, schedules)
        Hs = [res[s]["pooled"][-1] for s in schedules]
        dsm = {ds: float(np.mean([res[s]["hd"][ds] for s in schedules])) for ds in res[schedules[0]]["hd"]}
        row = {"rule": name, "K": a.K, "wk": a.wkfile, "H_mean": float(np.mean(Hs)), "H_ds_mean": dsm,
               "per_schedule": {s: {"H": res[s]["pooled"][-1], "pooled": [float(x) for x in res[s]["pooled"]],
                                    "seed_H": [float(x) for x in res[s]["seed_H"]],
                                    "hd": {d: float(v) for d, v in res[s]["hd"].items()}} for s in schedules}}
        rows = [r for r in rows if not (r["rule"] == name and r["K"] == a.K and r["wk"] == a.wkfile)] + [row]
        json.dump(rows, open(out, "w"), indent=1)
        ps = " ".join(f"{s[:3]} {res[s]['pooled'][-1]:.4f}" for s in schedules)
        p = np.mean([res[s]["pooled"] for s in schedules], 0)
        print(f"{name:22s} H {np.mean(Hs):.4f} [{ps}] Along {p[0]:.3f} Llong {p[1]:.3f} Ashort {p[2]:.3f} Lshort {p[3]:.3f} | "
              + " ".join(f"{d[:4]} {v:.3f}" for d, v in dsm.items()) + f" ({time.time() - t0:.0f}s)", flush=True)


def cmd_wlearn(argv):
    """LDA component weights from the test-shaped cache, as wlearn.py: per held-out dataset from the other datasets' outputs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("out")
    ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--shrink", type=float, default=0.1)
    ap.add_argument("--groups", default="short,long")
    a = ap.parse_args(argv)
    C = load_tag(a.tag, lib.DATASETS)
    D0 = pickle.load(open(os.path.join(CACHE, f"ts_{a.tag}_{next(iter(C))[1]}.pkl"), "rb"))
    delay = lib.FS - max(D0["lags"])
    feats = {}
    for (g, ds, sub), lst in C.items():
        if g not in a.groups.split(","):
            continue
        rows = []
        for rx, ry, att in lst:
            rx, ry = rx[:, :a.K].astype(np.float32), ry[:, :, :a.K].astype(np.float32)
            d = np.stack([lib.ew_corr_diff(rx[:, j], ry[:, :, j], a.tau * lib.FS, delay) for j in range(a.K)], 1)
            sgn = 1 - 2 * att.astype(np.float64)
            idx = np.arange(int(a.tau * lib.FS), len(att), lib.FS)
            rows.append(d[idx] * sgn[idx, None])
        feats.setdefault((ds, g), []).append(np.concatenate(rows))

    def lda(dsets):
        mus, covs = [], []
        for key, v in feats.items():
            if key[0] in dsets:
                f = np.concatenate(v)
                mus.append(f.mean(0))
                covs.append(np.cov(f.T))
        mu, Cv = np.mean(mus, 0), np.mean(covs, 0)
        Cv = (1 - a.shrink) * Cv + a.shrink * np.trace(Cv) / len(Cv) * np.eye(len(Cv))
        w = np.linalg.solve(Cv, mu)
        return (w / np.abs(w).sum() * len(w)).tolist()

    dss = sorted({k[0] for k in feats})
    res = {ds: lda([d for d in dss if d != ds]) for ds in dss}
    res["ALL"] = lda(dss)
    for k, v in res.items():
        print(f"{k:22s}", np.round(v, 2))
    json.dump(res, open(os.path.join(lib.ROOT, a.out), "w"))


if __name__ == "__main__":
    {"stats": cmd_stats, "prep": cmd_prep, "eval": cmd_eval, "wlearn": cmd_wlearn}[sys.argv[1]](sys.argv[2:])
