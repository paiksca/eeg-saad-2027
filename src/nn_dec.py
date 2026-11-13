"""Neural EEG and envelope encoders trained to separate the attended from the unattended stream, for the test-shaped CV.
The EEG encoder reads EEG from t to t + 13 samples in its first layer and only the past after that, the envelope encoder
reads the 32 past samples, so its component signals plug into the same EW correlation rule as the CCA (lookahead 1000 ms).
Writes cache/ts_<tag>_<fold>.pkl in cv_testshape.py's format and the learned component weights to logs/wk_<tag>.json.
Usage: nn_dec.py <tag> --fold <ds> [--arch lin|deep] [--K 6] [--steps 6000] [--win 10]
--fold ALL trains on all five training sets and saves models/nn_<tag>.pt."""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv_testshape as ts  # noqa: E402
import lib  # noqa: E402

LOOK, PAST = 13, 32


class CausalConv(nn.Module):
    def __init__(self, cin, cout, k, dil=1):
        super().__init__()
        self.pad = (k - 1) * dil
        self.conv = nn.Conv1d(cin, cout, k, dilation=dil)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class Enc(nn.Module):
    def __init__(self, arch, K, H=16, C=58):
        super().__init__()
        self.arch = arch
        self.eeg0 = nn.Conv1d(C, H if arch == "deep" else K, LOOK + 1)  # output t reads x[t .. t + 13]
        if arch == "deep":
            self.blocks = nn.ModuleList([CausalConv(H, H, 3, d) for d in (1, 2, 4, 8)])
            self.eeg_out = nn.Conv1d(H, K, 1)
            self.env0 = nn.Conv1d(2, 8, PAST + 1)
            self.env_blk = CausalConv(8, 8, 3, 2)
            self.env_out = nn.Conv1d(8, K, 1)
        else:
            self.env0 = nn.Conv1d(2, K, PAST + 1)  # output t reads e[t - 32 .. t]
        self.w = nn.Parameter(torch.ones(K))
        self.scale = nn.Parameter(torch.tensor(5.0))

    def eeg(self, x):
        """x [B, C, T] -> [B, K, T], zero padded past the end as lib.lagged."""
        h = self.eeg0(F.pad(x, (0, LOOK)))
        if self.arch == "deep":
            h0 = h
            for b in self.blocks:
                h = h + F.gelu(b(h))
            h = self.eeg_out(h + h0)
        return h

    def env(self, e):
        """e [B, 2, T] (envelope and onset of one stream) -> [B, K, T]."""
        h = self.env0(F.pad(e, (PAST, 0)))
        if self.arch == "deep":
            h = self.env_out(h + F.gelu(self.env_blk(F.gelu(h))))
        return h


def corr(a, b, eps=1e-6):
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / torch.sqrt((a * a).sum(-1) * (b * b).sum(-1) + eps)


def load_train(held):
    data = {}
    for ds in lib.DATASETS:
        if ds == held:
            continue
        lst = []
        for f in lib.subject_files(ds):
            for tr in lib.load_subject(f):
                e = np.stack([lib.stimfeat(tr["env"][:, j], True) for j in range(2)], 0)  # [2 streams, T, 2]
                lst.append((tr["eeg"].T.astype(np.float16), np.transpose(e, (0, 2, 1)).astype(np.float32), tr["att"]))
        data[ds] = lst
    return data


def batch(data, rng, B, W):
    dss = list(data)
    X, Ea, Eu = [], [], []
    for _ in range(B):
        lst = data[dss[rng.integers(len(dss))]]
        x, e, att = lst[rng.integers(len(lst))]
        T = x.shape[1]
        s = rng.integers(PAST, T - W - LOOK)
        a = att[s:s + W]
        j = int(a[0])
        X.append(x[:, s:s + W + LOOK].astype(np.float32))
        Ea.append(e[j][:, s - PAST:s + W])
        Eu.append(e[1 - j][:, s - PAST:s + W])
    return (torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Ea)), torch.from_numpy(np.stack(Eu)))


def window_logit(m, X, Ea, Eu):
    """Windowed version of the model for training: inputs carry their own lookahead and past context."""
    h = m.eeg0(X)
    if m.arch == "deep":
        h0 = h
        for b in m.blocks:
            h = h + F.gelu(b(h))
        h = m.eeg_out(h + h0)

    def env(e):
        g = m.env0(e)
        if m.arch == "deep":
            g = m.env_out(g + F.gelu(m.env_blk(F.gelu(g))))
        return g
    ga, gu = env(Ea), env(Eu)
    d = corr(h, ga) - corr(h, gu)
    return m.scale * (d * m.w).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--fold", required=True)
    ap.add_argument("--arch", default="deep")
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--win", type=float, default=10.0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    data = load_train(a.fold)
    print("loaded", {k: len(v) for k, v in data.items()}, f"{time.time() - t0:.0f}s", flush=True)
    m = Enc(a.arch, a.K)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)
    W = int(a.win * lib.FS)
    run = []
    for step in range(a.steps):
        X, Ea, Eu = batch(data, rng, a.B, W)
        z = window_logit(m, X, Ea, Eu)
        loss = F.softplus(-z).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run.append(((z > 0).float().mean().item(), loss.item()))
        if (step + 1) % 500 == 0:
            r = np.mean(run[-500:], 0)
            print(f"step {step + 1} acc {r[0]:.3f} loss {r[1]:.4f} {time.time() - t0:.0f}s", flush=True)
    del data
    m.eval()
    if a.fold == "ALL":  # final model on all training sets: no held-out inference
        torch.save(m.state_dict(), os.path.join(lib.ROOT, "models", f"nn_{a.tag}.pt"))
        print("done ALL", f"{time.time() - t0:.0f}s", flush=True)
        return
    out = {"lags": list(range(LOOK + 1)), "elags": list(range(-PAST, 1)), "args": vars(a), "comp": {}}
    with torch.no_grad():
        for f in lib.subject_files(a.fold):
            sub = os.path.basename(f)[:-4]
            trials = ts.load_raw(f)
            for g in ("short", "long"):
                lst = []
                for x, e, att, mask in trials:
                    for s0, s1 in ts.pieces(len(att), g, a.fold):
                        xc, ec = ts.zs(x[s0:s1]), ts.zs(e[s0:s1])
                        rx = m.eeg(torch.from_numpy(xc.T[None].astype(np.float32)))[0].T.numpy()
                        ry = np.stack([m.env(torch.from_numpy(lib.stimfeat(ec[:, j], True).T[None].copy()))[0].T.numpy()
                                       for j in range(2)], 1)
                        lst.append((rx.astype(np.float16), ry.astype(np.float16), att[s0:s1].astype(np.int8)))
                out["comp"][(g, a.fold, sub)] = lst
    pickle.dump(out, open(os.path.join(ts.CACHE, f"ts_{a.tag}_{a.fold}.pkl"), "wb"))
    torch.save(m.state_dict(), os.path.join(ts.CACHE, f"nn_{a.tag}_{a.fold}.pt"))
    json.dump({a.fold: m.w.detach().numpy().tolist()}, open(os.path.join(lib.ROOT, "logs", "ts", f"wk_{a.tag}_{a.fold}.json"), "w"))
    print("done", a.fold, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
