"""Scoring under the Evaluation Criteria of 2026-11-05 (web/comp_1105_0912.json).
H uses kappa = max(0, 2 Acc - 1), and the switch search window is [t0, min(t0 + 100 s, t_next)], with t_next the next
switch in the same trial or the trial end. lib.score_subject keeps the older metric (window clipped at the trial end only)."""
import numpy as np

import lib


def kappa(acc):
    return max(0.0, 2.0 * acc - 1.0)


def hmean(a, b):
    return 2 * a * b / (a + b) if a + b > 0 else 0.0


def h_kappa(acc, L):
    return hmean(kappa(acc), L)


def switch_latency_next(dec, att, switches, fs, search=100.0, sustain=0.5, tau0=60.0, incl_next=False):
    """As lib.switch_latency, but the search window ends at the sample before the next switch of the trial
    (at the next switch itself with incl_next). The sustain run may extend past the window end, as in the reference scorer."""
    n_s = int(round(search * fs))
    n_sus = max(1, int(round(sustain * fs)))
    N = len(dec)
    ells = []
    for j, i0 in enumerate(switches):
        new, old = att[i0], att[i0 - 1]
        nxt = switches[j + 1] if j + 1 < len(switches) else N
        lo, hi = i0, min(N - 1, i0 + n_s, nxt if incl_next else nxt - 1)
        seg = dec[lo:hi + 1]
        ext = min(N, lo + len(seg) + n_sus - 1)
        c = lib._tau((seg == old).astype(np.int64), (seg == new).astype(np.int64), dec[lo:ext] == new, lo, N, n_sus)
        ells.append(0.0 if c < 0 else np.exp(-(c / fs) / tau0))
    return ells


def latency_subject(decs, atts, fs, incl_next=False):
    """Median per-switch score of one subject under the new window. decs, atts: lists of per-trial arrays."""
    ells = []
    for d, a in zip(decs, atts):
        sw = np.nonzero(np.diff(a) != 0)[0] + 1
        ells += switch_latency_next(d, a, sw, fs, incl_next=incl_next)
    return float(np.median(ells)) if ells else np.nan
