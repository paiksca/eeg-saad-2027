"""Predict per-sample labels (128 Hz) for every subject in a CND folder and write CSVs in the baseline format.
Usage: predict_cnd.py <model.pkl> <dataCND folder or npz folder> <out dir> [--gt]
Each subject file gives <out>/test_sample_NNN.csv with columns time_index,label,trial (0-based; label 0 = envelope 1).
--gt also writes <out>/groundtruth/GTlabels_test_sample_NNN.csv from the attendedStream field (training data only)."""
import argparse
import glob
import os
import pickle
import re

import numpy as np
import scipy.io as sio

import lib
import model

CH58 = ['Fp1','AF3','F1','F3','F5','F7','FT7','FC5','FC3','FC1','C1','C3','C5','T7','TP7','CP5','CP3','CP1','P1','P3','P5','P7','PO7',
        'PO3','O1','Oz','POz','Pz','CPz','Fpz','Fp2','AF4','Fz','F2','F4','F6','F8','FT8','FC6','FC4','FC2','FCz','Cz','C2','C4','C6','T8','TP8',
        'CP6','CP4','CP2','P2','P4','P6','P8','PO8','PO4','O2']


def read_cnd(sub_path, stim_path):
    """Yield (eeg [T, 58], env [T, 2], mask, att or None) per trial from extended-CND .mat files at 32 Hz."""
    n = sio.loadmat(sub_path, squeeze_me=True, struct_as_record=False)["neural"]
    st = sio.loadmat(stim_path, squeeze_me=True, struct_as_record=False)["stim"]
    assert int(n.fs) == lib.FS, f"expected {lib.FS} Hz preprocessed data, got {n.fs}"
    low = [str(c.labels).lower() for c in np.atleast_1d(n.chanlocs)]
    idx = [low.index(c.lower()) if c.lower() in low else -1 for c in CH58]
    mask = np.array([i >= 0 for i in idx])
    names = [str(x) for x in np.atleast_1d(st.names)]
    rows = sorted([i for i, x in enumerate(names) if re.search(r"_stream\d+$", x)], key=lambda i: int(re.search(r"(\d+)$", names[i]).group(1)))
    sd = st.data.reshape(len(names), -1)
    for t, x in enumerate(np.atleast_1d(n.data)):
        x = np.asarray(x, np.float64)
        y = np.zeros((len(x), 58))
        for j, i in enumerate(idx):
            if i >= 0:
                y[:, j] = x[:, i]
        env = np.stack([np.asarray(sd[r, t], np.float64).ravel()[: len(x)] for r in rows], 1)
        att = np.asarray(n.attendedStream[t]).ravel() - 1 if hasattr(n, "attendedStream") else None
        yield y, env, mask, att


def read_npz(path):
    z = np.load(path)
    for t in np.unique(z["trial"]):
        s = z["trial"] == t
        yield z["eeg"][s], z["env"][s], z["chmask"], z["att"][s].astype(int) - 1


def write_csv(path, labs):
    with open(path, "w") as f:
        f.write("time_index,label,trial\n")
        for t, lab in enumerate(labs):
            for i, v in enumerate(lab):
                f.write(f"{i},{int(v)},{t}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--gt", action="store_true")
    ap.add_argument("--raw-len", action="store_true", help="take each trial's 128 Hz length from the raw dataSub<N>.mat next to the pre_ file")
    args = ap.parse_args()
    m = pickle.load(open(args.model, "rb"))
    os.makedirs(args.out, exist_ok=True)
    if args.gt:
        os.makedirs(os.path.join(args.out, "groundtruth"), exist_ok=True)
    subs = sorted(glob.glob(os.path.join(args.src, "pre_dataSub*.mat")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    if subs:
        items = [(int(re.findall(r"\d+", os.path.basename(p))[0]), read_cnd(p, p.replace("pre_dataSub", "pre_dataStim"))) for p in subs]
    else:
        items = [(int(re.findall(r"\d+", os.path.basename(p))[0]), read_npz(p)) for p in sorted(glob.glob(os.path.join(args.src, "sub*.npz")))]
    for k, (sid, gen) in enumerate(items, 1):
        labs, gts = [], []
        lens = None
        if args.raw_len and subs:
            raw = sio.loadmat(os.path.join(args.src, f"dataSub{sid}.mat"), squeeze_me=True, struct_as_record=False)["neural"]
            assert int(raw.fs) == model.OUT_FS
            lens = [np.asarray(x).shape[0] for x in np.atleast_1d(raw.data)]
        for t, (eeg, env, mask, att) in enumerate(gen):
            labs.append(model.predict_trial(eeg, env, mask, m, n128=lens[t] if lens else None))
            if att is not None:
                gts.append(model.to_128(att, len(labs[-1])))
        write_csv(os.path.join(args.out, f"test_sample_{k:03d}.csv"), labs)
        if args.gt:
            write_csv(os.path.join(args.out, "groundtruth", f"GTlabels_test_sample_{k:03d}.csv"), gts)
        print("subject", sid, "->", f"test_sample_{k:03d}.csv", "trials", len(labs), flush=True)
