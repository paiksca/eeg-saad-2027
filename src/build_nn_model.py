"""Add neural encoders (nn_dec.py --fold ALL) to a trained CCA model: a new model file with the CCA arrays unchanged.
The component weights are the CCA weights followed by beta times each encoder's learned weights, scaled so their absolute
values sum to the encoder's component count (as in cv_testshape.py eval --tag2).
Usage: build_nn_model.py <cca model.pkl> <out.pkl> --nn models/nn_<tag>.pt [--nn ...] --arch deep --beta 2 [--K 6]"""
import argparse
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nn_dec  # noqa: E402
import nnfwd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("out")
ap.add_argument("--nn", action="append", required=True)
ap.add_argument("--arch", default="deep")
ap.add_argument("--K", type=int, default=6)
ap.add_argument("--beta", type=float, default=2.0)
a = ap.parse_args()
m = pickle.load(open(a.base, "rb"))
wk = list(np.asarray(m["wk"], np.float64))
m["nn"] = []
for p in a.nn:
    enc = nn_dec.Enc(a.arch, a.K)
    enc.load_state_dict(torch.load(p, map_location="cpu"))
    e = nnfwd.export(enc.state_dict(), a.arch)
    w = e["w"] / np.abs(e["w"]).sum() * a.K
    wk += list(a.beta / len(a.nn) * w)
    m["nn"].append(e)
m["wk"] = wk
m["nn_args"] = vars(a)
pickle.dump(m, open(a.out, "wb"))
print("wrote", a.out, "components", len(wk), "weights", np.round(wk, 3))
