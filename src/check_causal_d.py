"""Strict lookahead check on the continuous decision variable of an ew-rule model (before the sign).
Perturbs EEG and envelopes from sample s on. Reports how far before s the decision variable first changes.
Usage: check_causal_d.py <model.pkl>"""
import pickle, sys
import numpy as np
import lib, model
m = pickle.load(open(sys.argv[1], "rb"))
assert m["rule"]["kind"] == "ew"
tr = lib.load_subject(lib.subject_files("USTC2026")[0])[0]
x, e = tr["eeg"].astype(np.float64), tr["env"].astype(np.float64)
delay = lib.FS - max(m["lags"])
def dvar(x, e):
    rx, ry = model.components(x, e, m)
    wk = np.asarray(m["wk"]) if m.get("wk") is not None else np.ones(rx.shape[1])
    return lib.multi(lib.ew_corr_diff, rx, ry, m["rule"]["tau"] * lib.FS, delay, wk)
rng = np.random.default_rng(1)
d0 = dvar(x, e)
worst = 0.0
for s in rng.integers(500, len(x) - 50, 10):
    x2, e2 = x.copy(), e.copy()
    x2[s:] += rng.standard_normal(x2[s:].shape)
    e2[s:] += rng.standard_normal(e2[s:].shape)
    ch = np.nonzero(np.abs(dvar(x2, e2) - d0) > 1e-12)[0]
    worst = max(worst, (s - ch[0]) / lib.FS)
print(f"decision variable first changes {worst:.4f} s before the perturbation (limit 1 s):", "OK" if worst <= 1 + 1e-9 else "VIOLATION")
