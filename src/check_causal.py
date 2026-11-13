"""Check the 1 s lookahead: perturb EEG and envelopes from sample s on and confirm no 128 Hz label before s/32 - 1 s changes.
Per-trial z-scoring (exempt from the rule) is applied once before the perturbation. Usage: check_causal.py <model.pkl> [pre_dataSub<N>.mat]
With a pre_dataSub file it also checks the full submission path (make_submission.read_cnd, model.predict_trial with CAR,
the 128 Hz hold and an output length that is not a multiple of 4) on the continuous decision variable and on the labels.
Only the per-trial z-score statistics are frozen there, because that step is exempt and reads the whole trial."""
import os
import pickle
import sys

import numpy as np

import lib
import model

m = pickle.load(open(sys.argv[1], "rb"))
tr = lib.load_subject(lib.subject_files("AVGCAAD2024")[0])[0]
x, e = tr["eeg"].astype(np.float64), tr["env"].astype(np.float64)
rng = np.random.default_rng(0)
worst = 0
for s in rng.integers(2000, len(x) - 100, 12):
    lab0 = model.to_128(model.decide(*model.components(x, e, m), m), 4 * len(x))
    x2, e2 = x.copy(), e.copy()
    x2[s:] = rng.standard_normal(x2[s:].shape) * 5
    e2[s:] = e2[s:, ::-1] + rng.standard_normal(e2[s:].shape)
    lab1 = model.to_128(model.decide(*model.components(x2, e2, m), m), 4 * len(x))
    diff = np.nonzero(lab0 != lab1)[0]
    if len(diff):
        first = diff[0] / 128.0
        worst = max(worst, s / 32 - first)
print("max lookahead used (s):", worst, "OK" if worst <= 1.0 + 1e-9 else "VIOLATION")

if len(sys.argv) > 2:
    import make_submission as ms
    eeg, env, mask, _ = next(ms.read_cnd(sys.argv[2], sys.argv[2].replace("pre_dataSub", "pre_dataStim")))
    T = 6000  # first 187.5 s of trial 0 keeps the check fast
    eeg, env = eeg[:T], env[:T]
    n128 = 4 * T - 3  # a raw length that is not a multiple of 4
    x0, e0 = model.preprocess_trial(eeg, env, mask)
    xm = eeg.copy()
    xm[:, mask] -= xm[:, mask].mean(1, keepdims=True)
    mu, sd = xm.mean(0), np.where(xm.std(0) == 0, 1, xm.std(0))
    emu, esd = env.mean(0), np.where(env.std(0) == 0, 1, env.std(0))

    def frozen(eeg_, env_, mask_):
        """CAR per sample (causal) with the unperturbed trial's z-score statistics (the exempt step)."""
        y = eeg_.astype(np.float64).copy()
        y[:, mask_] -= y[:, mask_].mean(1, keepdims=True)
        return (y - mu) / sd, (env_.astype(np.float64) - emu) / esd

    assert np.allclose(frozen(eeg, env, mask)[0], x0) and np.allclose(frozen(eeg, env, mask)[1], e0)
    model.preprocess_trial = frozen
    decide_lab = model.decide

    def decide_cont(rx, ry, m_):
        return lib.multi(lib.ew_corr_diff, rx, ry, m_["rule"]["tau"] * lib.FS, lib.FS - max(m_["lags"]), m_.get("wk"))

    d0 = None
    worst_d = worst_l = 0.0
    for s in rng.integers(700, T - 50, 10):
        eeg2, env2 = eeg.copy(), env.copy()
        eeg2[s:] += rng.standard_normal(eeg2[s:].shape) * eeg.std()
        env2[s:] = env2[s:, ::-1] + rng.standard_normal(env2[s:].shape) * env.std()
        model.decide = decide_cont
        if d0 is None:
            d0 = model.predict_trial(eeg, env, mask, m, n128=n128)
        d1 = model.predict_trial(eeg2, env2, mask, m, n128=n128)
        model.decide = decide_lab
        l0 = model.predict_trial(eeg, env, mask, m, n128=n128)
        l1 = model.predict_trial(eeg2, env2, mask, m, n128=n128)
        assert len(d0) == len(l0) == n128
        ch = np.nonzero(np.abs(d1 - d0) > 1e-12)[0]
        cl = np.nonzero(l1 != l0)[0]
        if len(ch):
            worst_d = max(worst_d, s / 32 - ch[0] / 128)
        if len(cl):
            worst_l = max(worst_l, s / 32 - cl[0] / 128)
    ok = worst_d <= 1 + 1e-9 and worst_l <= 1 + 1e-9
    print(f"full pipeline from {os.path.basename(sys.argv[2])}, 128 Hz output of {n128} samples: decision variable first changes "
          f"{worst_d:.4f} s and labels {worst_l:.4f} s before the perturbation (limit 1 s):", "OK" if ok else "VIOLATION")
