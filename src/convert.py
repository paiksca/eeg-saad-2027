"""Download each subject's preprocessed CND files from the NJU box zip, convert to a compact npz, delete the .mat.
Usage: convert.py <DATASET> [max_subjects]
npz fields: eeg float32 [T, 58] (channel set CH58, zero where missing), env float32 [T, 2], att int8 [T] (1/2, 0 undefined),
az float32 [T] attended azimuth, trial int16 [T], cond int16 [n_trials], chmask bool [58], fs."""
import os, sys, re, shutil
import numpy as np, scipy.io as sio
from remotezip import RemoteZip
import rangefetch
URL = "https://box.nju.edu.cn/d/46b45dbcf6b5408482ca/files/?p=/{}.zip&dl=1"
CH58 = ['Fp1','AF3','F1','F3','F5','F7','FT7','FC5','FC3','FC1','C1','C3','C5','T7','TP7','CP5','CP3','CP1','P1','P3','P5','P7','PO7',
        'PO3','O1','Oz','POz','Pz','CPz','Fpz','Fp2','AF4','Fz','F2','F4','F6','F8','FT8','FC6','FC4','FC2','FCz','Cz','C2','C4','C6','T8','TP8',
        'CP6','CP4','CP2','P2','P4','P6','P8','PO8','PO4','O2']
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ds = sys.argv[1]
maxs = int(sys.argv[2]) if len(sys.argv) > 2 else 999
tmp = os.path.join(ROOT, "data", "raw_tmp", ds); out = os.path.join(ROOT, "data", "npz", ds)
os.makedirs(tmp, exist_ok=True); os.makedirs(out, exist_ok=True)

def labels_of(n):
    return [str(c.labels) for c in np.atleast_1d(n.chanlocs)]

if True:
    names = list(rangefetch.index(ds + ".zip"))
    subs = sorted({int(m.group(1)) for x in names for m in [re.search(r"/pre_dataSub(\d+)\.mat$", x)] if m})
    extra = [x for x in names if x.endswith((".m", ".csv", ".xlsx")) or "chanInfo" in x]
    for x in extra:
        dst = os.path.join(out, os.path.basename(x))
        if not os.path.exists(dst):
            rangefetch.fetch(ds + ".zip", x, dst)
    for sub in subs[:maxs]:
        dst = os.path.join(out, f"sub{sub:03d}.npz")
        if os.path.exists(dst):
            continue
        files = {}
        for kind in ("Sub", "Stim"):
            m = f"{ds}/dataCND/pre_data{kind}{sub}.mat"
            p = os.path.join(tmp, os.path.basename(m))
            if not os.path.exists(p):
                rangefetch.fetch(ds + ".zip", m, p)
            files[kind] = p
        n = sio.loadmat(files["Sub"], squeeze_me=True, struct_as_record=False)["neural"]
        st = sio.loadmat(files["Stim"], squeeze_me=True, struct_as_record=False)["stim"]
        labs = labels_of(n); low = [l.lower() for l in labs]
        idx = [low.index(c.lower()) if c.lower() in low else -1 for c in CH58]
        snames = [str(x) for x in np.atleast_1d(st.names)]
        rows = [i for i, x in enumerate(snames) if re.search(r"_stream\d+$", x)]
        rows = sorted(rows, key=lambda i: int(re.search(r"(\d+)$", snames[i]).group(1)))
        data = np.atleast_1d(n.data); sd = st.data.reshape(len(snames), -1)
        E, V, A, Z, TR = [], [], [], [], []
        for t in range(len(data)):
            x = np.asarray(data[t], dtype=np.float64)
            if x.ndim == 1: x = x[:, None]
            y = np.zeros((x.shape[0], len(CH58)), np.float32)
            for j, i in enumerate(idx):
                if i >= 0: y[:, j] = x[:, i]
            T = x.shape[0]
            env = np.stack([np.asarray(sd[r, t], dtype=np.float64).ravel()[:T] for r in rows], 1)
            assert env.shape[0] == T, (sub, t, env.shape, T)
            a = np.asarray(n.attendedStream[t]).ravel() if hasattr(n, "attendedStream") else np.zeros(T)
            zz = np.asarray(n.attendedAzimuth[t], dtype=np.float64).ravel() if hasattr(n, "attendedAzimuth") else np.full(T, np.nan)
            if a.size == 1: a = np.full(T, a.item())
            if zz.size == 1: zz = np.full(T, zz.item())
            # labels with a different length are resampled by hold, as labelField() in the baseline's loadSubject.m
            if a.size != T: a = a[np.clip(np.round(np.linspace(0, a.size - 1, T)).astype(int), 0, a.size - 1)]
            if zz.size != T: zz = zz[np.clip(np.round(np.linspace(0, zz.size - 1, T)).astype(int), 0, zz.size - 1)]
            E.append(y); V.append(env.astype(np.float32)); A.append(a.astype(np.int8)); Z.append(zz.astype(np.float32))
            TR.append(np.full(T, t, np.int16))
        cond = np.atleast_1d(getattr(st, "condIdxs", np.zeros(len(data)))).astype(np.int16)
        tmpdst = os.path.join(out, f"tmp_sub{sub:03d}.npz")
        np.savez(tmpdst, eeg=np.concatenate(E), env=np.concatenate(V), att=np.concatenate(A), az=np.concatenate(Z),
                 trial=np.concatenate(TR), cond=cond, chmask=np.array([i >= 0 for i in idx]), fs=int(n.fs),
                 labels=np.array(labs), condnames=np.array([str(c) for c in np.atleast_1d(getattr(st, "condNames", []))]))
        os.rename(tmpdst, dst)
        os.remove(files["Sub"]); os.remove(files["Stim"])
        miss = [c for c, i in zip(CH58, idx) if i < 0]
        print(ds, sub, "trials", len(data), "T", sum(len(a) for a in A), "nch", len(labs), "missing", miss,
              "att", np.unique(np.concatenate(A)).tolist(), flush=True)
print("DONE", ds, flush=True)
