"""Score a prediction CSV folder against a ground-truth folder the way scorePredictions.m does (128 Hz, per subject).
Usage: score_csv.py <pred dir> <gt dir>"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

import lib

pred_dir, gt_dir = sys.argv[1], sys.argv[2]
accs, Ls = [], []
for g in sorted(glob.glob(os.path.join(gt_dir, "GTlabels_test_sample_*.csv"))):
    num = re.findall(r"(\d+)\.csv$", g)[0]
    G = pd.read_csv(g)
    P = pd.read_csv(os.path.join(pred_dir, f"test_sample_{num}.csv"))
    assert len(G) == len(P) and (G.trial.values == P.trial.values).all()
    d, a = P.label.values, G.label.values
    decs = [d[G.trial.values == t] for t in np.unique(G.trial)]
    atts = [a[G.trial.values == t] for t in np.unique(G.trial)]
    acc, L = lib.score_subject(decs, atts, 128)
    accs.append(acc)
    Ls.append(L)
A, L = np.mean(accs), np.nanmean(Ls)
print(f"subjects {len(accs)} Acc {A:.4f} L {L:.4f} H {2 * A * L / (A + L):.4f}")
