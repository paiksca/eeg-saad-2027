"""Predict per-sample attention labels for one or more test sets and pack them into a validated submission zip.

Usage:
  make_submission.py <model.pkl> <out.zip> --set NAME=DIR [--set NAME=DIR ...] --code-public true|false
                     [--layout official|dirs|flat] [--code-inside] [--no-code] [--gt]
  make_submission.py --inspect --set NAME=DIR [...]   (print rates, trial lengths and channel matches only)
  make_submission.py --check <zip> [model.pkl] --set NAME=DIR [...] [--layout official|dirs|flat]   (validate an
                     existing zip; with the model it also compares the code bundle with the working copy)

DIR is searched recursively for pre_dataSub<N>.mat + pre_dataStim<N>.mat (32 Hz extended CND), optionally with the
raw dataStim<N>.mat or dataSub<N>.mat next to them, which set each trial's 128 Hz output length (dataStim first, as
the organizers' checker reads it). A folder of converted sub<N>.npz files also works (development stand-in, length
4 x the 32 Hz length).

Format: one CSV per subject, test_sample_<N>.csv with N the subject number of the input file (3 digits), columns
time_index,label,trial, all 0-based, 128 Hz, label 0 = envelope stream 1 attended (attended-speaker-label).
Layout "official" is the test-phase structure of the organizers' prediction package (README of 2026-11-08):
submission_metadata.yaml at the zip root and the sets in nju/ and dlaad/ (so the set names must be nju and dlaad),
with the code bundle in <out stem>_code.zip beside the zip unless --code-inside puts it in code/. Layouts "dirs" and
"flat" are the older provisional ones (each set in NAME/, or one set at the root, code in code/). The answers to the
Codabench fact sheet (the three required questions and the acknowledgement of the chance-corrected accuracy) are entered with the submission, so they go to
<out>.factsheet.json beside the zip, and the per-subject manifest to <out>.manifest.json.
Run with python -I if the inputs are untrusted downloads: this file puts its own folder on sys.path."""
import argparse
import glob
import hashlib
import io
import json
import os
import pickle
import re
import subprocess
import sys
import time
import zipfile

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
import lib  # noqa: E402
import model  # noqa: E402
import scipy.io as sio  # noqa: E402
from predict_cnd import CH58, read_npz  # noqa: E402

HEADER = "time_index,label,trial"
ALIAS = {"t3": "t7", "t4": "t8", "t5": "p7", "t6": "p8"}  # old 10-20 names, used only when the 10-10 name is absent


def chan_labels(n):
    low = [str(c.labels).strip().lower() for c in np.atleast_1d(n.chanlocs)]
    return [ALIAS[c] if c in ALIAS and ALIAS[c] not in low else c for c in low]


CODE_FILES = ["lib.py", "model.py", "rawprep.py", "predict_cnd.py", "make_submission.py", "train_final.py", "wlearn.py", "cv_cca.py",
              "cv.py", "rules.py", "convert.py", "rangefetch.py", "fetch_test.py", "webcb.py", "check_causal.py",
              "check_causal_d.py", "score_csv.py", "summ.py", "env.sh", "nnfwd.py", "nn_dec.py", "build_nn_model.py",
              "cv_testshape.py", "metric_k.py"]
COMP_JSON = os.path.join(ROOT, "web", "comp_1108_1811.json")
OFFICIAL_SETS = ("nju", "dlaad")
METADATA_NAME = "submission_metadata.yaml"
LABEL_TYPE = "attended-speaker-label"  # labels index the *_stream<k> rows in order of k, as the organizers' loader orders them


# ---------- inputs ----------

def subject_number(path):
    return int(re.search(r"(\d+)\.(mat|npz)$", os.path.basename(path)).group(1))


def find_subjects(d, from_raw=False):
    """{N: {"pre": path, "stim": path, "raw": path or None}} or {N: {"npz": path}} for one test-set folder.
    With from_raw and no pre_ files: {N: {"pre": raw dataSub, "stim": raw dataStim, "raw": raw dataSub, "fromraw": True}}."""
    out = {}
    for p in glob.glob(os.path.join(d, "**", "pre_dataSub*.mat"), recursive=True):
        if not re.fullmatch(r"pre_dataSub\d+\.mat", os.path.basename(p)):
            continue
        n = subject_number(p)
        stim = os.path.join(os.path.dirname(p), f"pre_dataStim{n}.mat")
        raw = os.path.join(os.path.dirname(p), f"dataSub{n}.mat")
        rawstim = os.path.join(os.path.dirname(p), f"dataStim{n}.mat")
        if n in out:
            raise SystemExit(f"subject {n} appears twice under {d}")
        if not os.path.exists(stim):
            raise SystemExit(f"missing {stim}")
        out[n] = {"pre": p, "stim": stim, "raw": raw if os.path.exists(raw) else None,
                  "rawstim": rawstim if os.path.exists(rawstim) else None}
    if not out:
        for p in glob.glob(os.path.join(d, "sub*.npz")):
            out[subject_number(p)] = {"npz": p}
    if not out:
        raws = [p for p in glob.glob(os.path.join(d, "**", "dataSub*.mat"), recursive=True) if re.fullmatch(r"dataSub\d+\.mat", os.path.basename(p))]
        if raws and not from_raw:
            raise SystemExit(f"{d} has raw dataSub files only; rerun with --from-raw to apply the ported preprocessCND.m band-pass and downsampling")
        for p in raws:
            stim = os.path.join(os.path.dirname(p), "dataStim" + os.path.basename(p)[len("dataSub"):])
            if not os.path.exists(stim):
                raise SystemExit(f"missing {stim}")
            out[subject_number(p)] = {"pre": p, "stim": stim, "raw": p, "fromraw": True}
    if not out:
        raise SystemExit(f"no pre_dataSub<N>.mat, sub<N>.npz or dataSub<N>.mat under {d}")
    return dict(sorted(out.items()))


def cells(x):
    """A MATLAB cell vector loaded with squeeze_me as a list (scipy returns a 1x1 cell as its bare content)."""
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel())
    return [x]


def read_cnd(sub_path, stim_path, from_raw=False):
    """Yield (eeg [T, 58], env [T, 2], mask, att or None) per trial from 32 Hz extended-CND files.
    As predict_cnd.read_cnd, but it accepts single-trial files and pads an envelope that is one sample short
    (preprocessCND.m allows a difference of 1) by holding its last value."""
    n = sio.loadmat(sub_path, squeeze_me=True, struct_as_record=False)["neural"]
    st = sio.loadmat(stim_path, squeeze_me=True, struct_as_record=False)["stim"]
    if from_raw:
        import rawprep
        if float(n.fs) != float(st.fs):
            raise SystemExit(f"raw EEG at {n.fs} Hz, envelopes at {st.fs} Hz ({sub_path})")
        prep = lambda v: rawprep.bandpass_down(v, float(n.fs))  # noqa: E731
    elif int(n.fs) != lib.FS or int(st.fs) != lib.FS:
        raise SystemExit(f"expected {lib.FS} Hz preprocessed data, got {n.fs} and {st.fs} ({sub_path})")
    else:
        prep = None
    low = chan_labels(n)
    idx = [low.index(c.lower()) if c.lower() in low else -1 for c in CH58]
    mask = np.array([i >= 0 for i in idx])
    names = [str(x) for x in np.atleast_1d(st.names)]
    rows = sorted([i for i, x in enumerate(names) if re.search(r"_stream\d+$", x)], key=lambda i: int(re.search(r"(\d+)$", names[i]).group(1)))
    if len(rows) != 2:
        raise SystemExit(f"{stim_path}: stimulus names {names}, expected two *_stream<k> envelopes")
    data = cells(n.data)
    sd = np.asarray(st.data, dtype=object).reshape(len(names), -1)
    if sd.shape[1] != len(data):
        raise SystemExit(f"{stim_path}: {sd.shape[1]} stimulus trials, {len(data)} EEG trials")
    atts = cells(n.attendedStream) if hasattr(n, "attendedStream") else None
    for t, x in enumerate(data):
        x = np.asarray(x, np.float64) if prep is None else prep(x)
        y = np.zeros((len(x), 58))
        for j, i in enumerate(idx):
            if i >= 0:
                y[:, j] = x[:, i]
        env = []
        for r in rows:
            e = np.asarray(sd[r, t], np.float64).ravel() if prep is None else prep(np.asarray(sd[r, t], np.float64).ravel())[:, 0]
            e = e[: len(x)]
            if len(x) - len(e) > 1:
                raise SystemExit(f"{stim_path} trial {t}: envelope has {len(e)} samples, EEG {len(x)}")
            env.append(np.concatenate([e, np.repeat(e[-1:], len(x) - len(e))]))
        att = None
        if atts is not None:
            a = np.asarray(atts[t]).ravel().astype(np.int64) - 1
            if a.size not in (1, len(x)):  # labels at the raw rate: hold onto the 32 Hz grid, as resampleHold does
                a = a[np.round(np.linspace(0, a.size - 1, len(x))).astype(int)]
            att = np.full(len(x), a.item()) if a.size == 1 else a
        yield y, np.stack(env, 1), mask, att


def load_neural(path):
    """The neural struct of a CND .mat file (v5 via scipy, v7.3 via h5py)."""
    try:
        return sio.loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=["neural"])["neural"]
    except NotImplementedError:
        import h5py

        class N:
            pass
        n = N()
        with h5py.File(path, "r") as f:
            g = f["neural"]
            n.fs = float(np.array(g["fs"]).ravel()[0])
            n.data = [np.array(f[r]).T for r in np.array(g["data"]).ravel()]
        return n


def stim_lengths(path):
    """Per-trial 128 Hz sample counts of a raw dataStim file, computed as the organizers' check_format.py does."""
    st = sio.loadmat(path, variable_names=["stim"])["stim"][0, 0]
    if float(np.asarray(st["fs"]).reshape(-1)[0]) != model.OUT_FS:
        raise SystemExit(f"{path}: stim.fs is not {model.OUT_FS}")
    data = st["data"]
    return [int(np.asarray(data[0, t]).size) for t in range(data.shape[1])]


def trial_lengths(info):
    """(32 Hz lengths, 128 Hz lengths, source of the 128 Hz lengths) for one subject, read from the files alone."""
    if "npz" in info:
        tr = np.load(info["npz"])["trial"]
        n32 = [int((tr == t).sum()) for t in np.unique(tr)]
        return n32, [4 * k for k in n32], "4 x 32 Hz"
    if info.get("fromraw"):
        raw = load_neural(info["raw"])
        n128 = [int(np.asarray(x).shape[0]) for x in cells(raw.data)]
        step = int(float(raw.fs) // lib.FS)
        return [-(-k // step) for k in n128], n128, "raw dataSub (preprocessed here)"
    pre = load_neural(info["pre"])
    n32 = [int(np.asarray(x).shape[0]) for x in cells(pre.data)]
    if info.get("rawstim"):
        n128 = stim_lengths(info["rawstim"])
        if len(n128) != len(n32):
            raise SystemExit(f"{info['rawstim']} has {len(n128)} trials, the pre_ file {len(n32)}")
        return n32, n128, "raw dataStim"
    if info["raw"] is None:
        return n32, [4 * k for k in n32], "4 x 32 Hz"
    raw = load_neural(info["raw"])
    if int(raw.fs) != model.OUT_FS:
        raise SystemExit(f"{info['raw']} is at {raw.fs} Hz, expected {model.OUT_FS}")
    n128 = [int(np.asarray(x).shape[0]) for x in cells(raw.data)]
    if len(n128) != len(n32):
        raise SystemExit(f"{info['raw']} has {len(n128)} trials, the pre_ file {len(n32)}")
    return n32, n128, "raw dataSub"


# ---------- prediction ----------

def predict_subject(info, m, n128):
    gen = read_npz(info["npz"]) if "npz" in info else read_cnd(info["pre"], info["stim"], info.get("fromraw", False))
    labs, gts, rep = [], [], {"nonfinite": 0}
    for t, (eeg, env, mask, att) in enumerate(gen):
        if env.shape[1] != 2:
            raise SystemExit(f"trial {t}: {env.shape[1]} envelope streams, expected 2")
        bad = ~np.isfinite(eeg).all(1) | ~np.isfinite(env).all(1)
        if bad.any():  # discontinuities or gaps: zero them so one sample cannot spoil the trial's z-score
            rep["nonfinite"] += int(bad.sum())
            eeg, env = np.nan_to_num(eeg, nan=0.0, posinf=0.0, neginf=0.0), np.nan_to_num(env, nan=0.0, posinf=0.0, neginf=0.0)
        rep["channels"] = int(mask.sum())
        rep["missing"] = [c for c, k in zip(CH58, mask) if not k]
        labs.append(model.predict_trial(eeg, env, mask, m, n128=n128[t]))
        if att is not None and (att >= 0).all():
            gts.append(model.to_128(att.astype(np.int64), n128[t]))
    return labs, gts, rep


def csv_bytes(labs):
    buf = io.StringIO()
    buf.write(HEADER + "\n")
    for t, lab in enumerate(labs):
        a = np.empty((len(lab), 3), np.int64)
        a[:, 0] = np.arange(len(lab))
        a[:, 1] = lab
        a[:, 2] = t
        np.savetxt(buf, a, fmt="%d", delimiter=",")
    return buf.getvalue().encode()


def lookahead_ms(m):
    """Decoder EEG lags plus the decision delay of the window rule, at the model rate."""
    delay = lib.FS - max(m["lags"])
    return 1000.0 * (max(m["lags"]) + delay) / lib.FS


# ---------- code bundle ----------

def code_bundle(model_path):
    files = {f"code/src/{f}": os.path.join(SRC, f) for f in CODE_FILES}
    files[f"code/models/{os.path.basename(model_path)}"] = model_path
    m = pickle.load(open(model_path, "rb"))
    wk = m["args"].get("wkfile")
    if wk:
        files[f"code/{wk}"] = os.path.join(ROOT, wk)
    extra = {"code/requirements.txt": subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                                     capture_output=True, text=True).stdout or freeze_uv(),
             "code/README.txt": README.format(model=os.path.basename(model_path), args=json.dumps(m["args"]), rule=m["args"]["rule"],
                                              tau=json.loads(m["args"]["rule"])["tau"], **nn_text(m, os.path.basename(model_path)),
                                              la=lookahead_ms(m), lag=1000 * max(m["lags"]) / lib.FS,
                                              delay=1000 * (lib.FS - max(m["lags"])) / lib.FS)}
    return files, extra


TORCH = "2.15.0"  # version used for training (separate venv, not in requirements.txt)


def nn_text(m, model):
    """README parts for a model with neural encoders (build_nn_model.py), empty for a CCA-only model."""
    if not m.get("nn"):
        return {"nn_step": "", "nn_cmds": "", "train_out": model, "eeg_readers": "The decoder reads", "they": "it scores",
                "env_users": "The envelope features use"}
    a = m["nn_args"]
    tags = [os.path.basename(p)[3:-3] for p in a["nn"]]
    step = (f"   src/nn_dec.py trains {len(tags)} small neural encoder pairs on the same data with PyTorch (--fold ALL). The EEG\n"
            "   encoder reads EEG from 0 to 13 samples after the envelope sample in its first layer, and its later causal,\n"
            "   dilated layers read only past samples. The envelope encoder reads the envelope and onset feature from 0 to 32\n"
            "   samples before it. nn_dec.py trains them so that the windowed correlation between their outputs is higher for\n"
            "   the attended stream than for the unattended one. src/build_nn_model.py appends the encoder outputs to the CCA\n"
            "   components. It scales each pair's learned weights to an absolute sum of 6 and multiplies them by the --beta\n"
            f"   value ({a['beta']:g}) divided by the number of pairs ({len(tags)}). src/nnfwd.py runs the encoders in NumPy, and\n"
            "   inference doesn't need PyTorch.\n")
    cmds = "".join(f"  python src/nn_dec.py {t} --fold ALL --arch {a['arch']} --steps 8000 --seed {t.rsplit('_s', 1)[1]}"
                   f"   (saves models/nn_{t}.pt, needs torch {TORCH})\n" for t in tags)
    cmds += (f"  python src/build_nn_model.py models/{os.path.basename(a['base'])} models/{model} "
             + " ".join(f"--nn models/nn_{t}.pt" for t in tags) + f" --arch {a['arch']} --beta {a['beta']:g}\n")
    return {"nn_step": step, "nn_cmds": cmds, "train_out": os.path.basename(a["base"]),
            "eeg_readers": "The CCA and the EEG encoders read", "they": "they score",
            "env_users": "The envelope features and the envelope encoders use"}


def freeze_uv():
    r = subprocess.run(["uv", "pip", "freeze", "--python", sys.executable], capture_output=True, text=True)
    return r.stdout


README = """EEG-sAAD 2027 entry by Samuel Paik-Heintz (Institute for Systems Biology). It runs on Python 3.12 on a CPU.

Pipeline
1. src/convert.py and src/rangefetch.py read the organizers' preprocessed 32 Hz CND files (1-9 Hz filtfilt and
   downsampling, as released) and keep the 58 channels that the BioSemi and NeuroScan layouts share. For inputs
   without preprocessed files, src/rawprep.py ports the band-pass and downsampling of preprocessCND.m.
2. src/train_final.py trains the model on all five training datasets. The decoder is a CCA with 6 components between
   time-lagged EEG (0 to 13 samples after the envelope sample) and the envelope plus its half-wave rectified
   derivative (0 to 32 samples before it). src/wlearn.py learns the component weights.
{nn_step}3. src/model.py runs inference per trial. It applies a common average reference and per-trial z-scoring (both
   exempt from the causality rule), adapts the EEG covariance within the trial from the trial's past EEG (without
   labels), computes an exponentially weighted correlation difference per component (tau {tau} s) and holds the
   decisions on the 128 Hz grid.
4. src/make_submission.py writes the CSVs and checks them.

To reproduce, source src/env.sh and run these commands.
  python src/train_final.py models/{train_out} --K 6 --onset --adapt 0.5 --rule '{rule}' --wkfile logs/wk_onad2.json
{nn_cmds}  python src/make_submission.py models/{model} out.zip --set nju=<NJU set folder> --set dlaad=<DLAAD set folder> --layout official --code-public true
  (each set folder holds dataCND/ with the pre_dataSub, pre_dataStim and dataStim files of the blind test set)
src/train_final.py ran with these arguments: {args}

The lookahead is {la:.0f} ms in total. {eeg_readers} EEG up to {lag:.1f} ms after the envelope sample {they},
and the label at time t uses the correlation computed up to t + {delay:.1f} ms. {env_users} past and present
envelope samples. The covariance adaptation for the rows from u onward uses only EEG rows before u. Because the
128 Hz label at sample j takes the 32 Hz decision floor(j / 4), it reads data up to at most j / 128 s + 1 s.
src/check_causal.py and src/check_causal_d.py perturb the inputs after a time point and confirm that no label or
decision changes more than 1 s before it.

Claude (Anthropic) generated the majority of this code under the author's direction. All AI-generated outputs were
reviewed and revised by the author, who assumes full responsibility for the final work.
"""


# ---------- validation ----------

def expected_for(sets, from_raw=False):
    """{set name: {N: [128 Hz length per trial]}} from the input files, independent of the predictor."""
    return {name: {n: trial_lengths(info)[1] for n, info in find_subjects(d, from_raw).items()} for name, d in sets.items()}


def code_zip_path(out):
    return os.path.splitext(out)[0] + "_code.zip"


def metadata_text(code_public, la):
    return (f"# Submission fact sheet, the same answers as the three required questions of the Codabench form\nlabel_type: {LABEL_TYPE}\n"
            f"code_public: {'true' if code_public else 'false'}\ndecoder_lookahead_ms: {la}\n")


def parse_metadata(text):
    """The three keys of submission_metadata.yaml with the organizers' checks (check_format.read_metadata)."""
    vals, errs = {}, []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            k, sep, v = line.partition(":")
            if not sep:
                errs.append(f"{METADATA_NAME}: expected 'key: value', got {raw.strip()!r}")
            vals[k.strip()] = v.strip().strip("'\"")
    for k in ("label_type", "code_public", "decoder_lookahead_ms"):
        if vals.get(k, "") in ("", "null", "~", "none", "None"):
            errs.append(f"{METADATA_NAME}: {k} must be filled in")
    if vals.get("label_type") not in (None, "attended-speaker-label", "attended-direction-label"):
        errs.append(f"{METADATA_NAME}: label_type {vals['label_type']!r}")
    if vals.get("code_public", "").lower() not in ("true", "false"):
        errs.append(f"{METADATA_NAME}: code_public {vals.get('code_public')!r}")
    try:
        la = float(vals.get("decoder_lookahead_ms", ""))
        if not (np.isfinite(la) and 0 <= la <= 1000):
            errs.append(f"{METADATA_NAME}: decoder_lookahead_ms {la} is outside [0, 1000]")
    except ValueError:
        errs.append(f"{METADATA_NAME}: decoder_lookahead_ms {vals.get('decoder_lookahead_ms')!r} is not a number")
    return vals, errs


def check_code(z, names, model_path):
    """Code bundle members of zip z against the working copy."""
    errs = []
    files, _ = code_bundle(model_path)
    for member, path in files.items():
        if member not in names:
            errs.append(f"code bundle lacks {member}")
        elif z.read(member) != open(path, "rb").read():
            errs.append(f"{member} differs from {path}")
    for member in ("code/requirements.txt", "code/README.txt"):
        if member not in names:
            errs.append(f"code bundle lacks {member}")
    return errs


def validate(zpath, expected, layout, factsheet=None, model_path=None, gt=None, code_inside=False):
    errs, notes = [], []
    meta = None
    if layout == "official" and set(expected) != set(OFFICIAL_SETS):
        errs.append(f"official layout needs the sets {list(OFFICIAL_SETS)}, got {sorted(expected)}")
    with zipfile.ZipFile(zpath) as z:
        if z.testzip() is not None:
            errs.append("zip CRC check failed")
        names = z.namelist()
        for n in names:
            if n.startswith(("/", "..")) or "/../" in n or n.startswith("__MACOSX") or os.path.basename(n).startswith("."):
                errs.append(f"bad member name {n}")
        csvs = [n for n in names if n.endswith(".csv")]
        want = {}
        for name, subs in expected.items():
            pre = "" if layout == "flat" else name + "/"
            for n in subs:
                want[f"{pre}test_sample_{n:03d}.csv"] = (name, n)
        if layout == "flat" and len(expected) != 1:
            errs.append("flat layout needs exactly one test set")
        if set(csvs) != set(want):
            errs.append(f"CSV names differ: missing {sorted(set(want) - set(csvs))[:5]}, extra {sorted(set(csvs) - set(want))[:5]}")
        if layout == "official":
            other = [n for n in names if n not in want and n != METADATA_NAME and not n.endswith("/")
                     and not (code_inside and n.startswith("code/"))]
            if other:
                errs.append(f"members outside the official structure: {other[:5]}")
            if METADATA_NAME not in names:
                errs.append(f"{METADATA_NAME} is missing from the zip root")
            else:
                meta, merrs = parse_metadata(z.read(METADATA_NAME).decode("utf-8-sig"))
                errs += merrs
        accs = {}
        for member, (name, n) in sorted(want.items()):
            if member not in names:
                continue
            raw = z.read(member).decode()
            head, _, body = raw.partition("\n")
            if head.strip() != HEADER:
                errs.append(f"{member}: header {head!r}")
                continue
            try:
                a = np.loadtxt(io.StringIO(body), delimiter=",", dtype=np.int64, ndmin=2)
            except ValueError as e:
                errs.append(f"{member}: not all integers ({e})")
                continue
            if a.shape[1] != 3:
                errs.append(f"{member}: {a.shape[1]} columns")
                continue
            ti, lab, tr = a[:, 0], a[:, 1], a[:, 2]
            lens = expected[name][n]
            if not np.isin(lab, (0, 1)).all():
                errs.append(f"{member}: labels outside {{0, 1}}")
            u = np.unique(tr)
            if (np.diff(tr) < 0).any() or len(u) != len(lens) or (u != np.arange(len(lens))).any():
                errs.append(f"{member}: trials {np.unique(tr).tolist()[:10]} do not run 0..{len(lens) - 1} in order")
                continue
            for t, L in enumerate(lens):
                s = ti[tr == t]
                if len(s) != L:
                    errs.append(f"{member} trial {t}: {len(s)} rows, the expected 128 Hz length is {L}")
                elif (s != np.arange(L)).any():
                    errs.append(f"{member} trial {t}: time_index is not 0..{L - 1}")
            if gt is not None and (name, n) in gt:
                g = np.concatenate(gt[(name, n)])
                if len(g) == len(lab):
                    accs.setdefault(name, []).append(float((g == lab).mean()))
        for name, v in accs.items():
            notes.append(f"{name}: accuracy against attendedStream, mean over {len(v)} subjects {np.mean(v):.4f} (sanity check)")
        if model_path is not None and (layout != "official" or code_inside):
            errs += check_code(z, names, model_path)
        secret = os.environ.get("CODABENCH_PASSWORD", "").encode()
        if len(secret) >= 4 and any(secret in z.read(n) for n in names):
            errs.append("a zip member contains the Codabench password")
    if model_path is not None and layout == "official" and not code_inside:
        cz = code_zip_path(zpath)
        if not os.path.exists(cz):
            errs.append(f"code bundle {cz} is missing")
        else:
            with zipfile.ZipFile(cz) as z:
                if z.testzip() is not None:
                    errs.append(f"{cz}: zip CRC check failed")
                errs += [f"{os.path.basename(cz)}: {e}" for e in check_code(z, z.namelist(), model_path)]
                secret = os.environ.get("CODABENCH_PASSWORD", "").encode()
                if len(secret) >= 4 and any(secret in z.read(n) for n in z.namelist()):
                    errs.append(f"a member of {cz} contains the Codabench password")
    if factsheet is not None and not os.path.exists(COMP_JSON):
        print(f"note: {COMP_JSON} is missing, so the fact sheet is not checked against the Codabench page", flush=True)
    elif factsheet is not None:
        fs = json.load(open(COMP_JSON))["fact_sheet"]
        if set(factsheet) != set(fs):
            errs.append(f"fact sheet keys {sorted(factsheet)} differ from Codabench {sorted(fs)}")
        for k, v in factsheet.items():
            q = fs.get(k, {})
            if q.get("selection") and v not in q["selection"]:
                errs.append(f"fact sheet {k}={v!r} is not one of {q['selection']}")
            if q.get("type") == "text" and not (isinstance(v, str) and v.strip()):
                errs.append(f"fact sheet {k} needs a non-empty string")
        la = factsheet.get("causality-restriction")
        if la is not None and not (str(la).replace(".", "", 1).isdigit() and float(la) <= 1000):
            errs.append(f"lookahead answer {la!r} is not a number of ms <= 1000")
        if meta is not None:
            if meta.get("label_type") != factsheet.get("label-type"):
                errs.append(f"label_type {meta.get('label_type')!r} differs from the fact sheet {factsheet.get('label-type')!r}")
            if meta.get("code_public", "").lower() != str(factsheet.get("code-public")).lower():
                errs.append(f"code_public {meta.get('code_public')!r} differs from the fact sheet {factsheet.get('code-public')!r}")
            try:
                if float(meta.get("decoder_lookahead_ms")) != float(factsheet.get("causality-restriction")):
                    errs.append("decoder_lookahead_ms differs from the fact sheet lookahead")
            except (TypeError, ValueError):
                pass
    return errs, notes


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--set", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--layout", choices=["official", "dirs", "flat"], default="official")
    ap.add_argument("--code-inside", action="store_true", help="official layout: put the code bundle in code/ inside the zip instead of <out stem>_code.zip")
    ap.add_argument("--code-public", choices=["true", "false"])
    ap.add_argument("--no-code", action="store_true")
    ap.add_argument("--gt", action="store_true", help="score against attendedStream when the inputs have it (development data)")
    ap.add_argument("--check", metavar="ZIP")
    ap.add_argument("--from-raw", action="store_true", help="for sets with raw dataSub/dataStim files only: apply the ported band-pass and downsampling (src/rawprep.py)")
    ap.add_argument("--inspect", action="store_true", help="print each subject's rates, trial lengths and channel match, then stop")
    a = ap.parse_args()
    sets = dict(s.split("=", 1) for s in a.set)
    t0 = time.time()
    if a.inspect:
        inspect(sets, a.from_raw)
        return
    if a.check:
        side = a.check + ".factsheet.json"
        errs, notes = validate(a.check, expected_for(sets, a.from_raw), a.layout, json.load(open(side)) if os.path.exists(side) else None,
                               a.model, code_inside=a.code_inside)
        report(errs, notes, a.check)
        return
    if a.code_public is None:
        raise SystemExit("--code-public true|false is required (Samuel decides)")
    if a.layout == "official" and set(sets) != set(OFFICIAL_SETS):
        raise SystemExit(f"the official layout needs --set nju=DIR --set dlaad=DIR, got {sorted(sets)}")
    m = pickle.load(open(a.model, "rb"))
    stage = {}
    manifest = {"model": os.path.abspath(a.model), "model_sha256": sha256(a.model), "layout": a.layout, "sets": {}, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    gt = {}
    for name, d in sets.items():
        subs = find_subjects(d, a.from_raw)
        manifest["sets"][name] = {"dir": os.path.abspath(d), "subjects": {}}
        for n, info in subs.items():
            n32, n128, src = trial_lengths(info)
            labs, gts, rep = predict_subject(info, m, n128)
            pre = "" if a.layout == "flat" else name + "/"
            stage[f"{pre}test_sample_{n:03d}.csv"] = csv_bytes(labs)
            if a.gt and len(gts) == len(labs):
                gt[(name, n)] = gts
            manifest["sets"][name]["subjects"][n] = {"trials": len(labs), "len32": n32, "len128": n128, "len128_source": src,
                                                     "not_multiple_of_4": [t for t, (p, q) in enumerate(zip(n32, n128)) if q != 4 * p],
                                                     "channels_matched": rep["channels"], "channels_missing": rep["missing"],
                                                     "nonfinite_samples": rep["nonfinite"], "frac_label1": float(np.mean(np.concatenate(labs)))}
            print(f"{name} subject {n}: {len(labs)} trials, {sum(n128)} samples at 128 Hz ({src}), "
                  f"{rep['channels']}/58 channels, {time.time() - t0:.0f} s", flush=True)
    factsheet = {"label-type": LABEL_TYPE, "code-public": a.code_public == "true",
                 "causality-restriction": f"{lookahead_ms(m):.0f}", "chance-accuracy": True}
    if a.layout == "official":
        stage[METADATA_NAME] = metadata_text(a.code_public == "true", factsheet["causality-restriction"]).encode()
    files, extra = ({}, {}) if a.no_code else code_bundle(a.model)
    separate = a.layout == "official" and not a.code_inside and not a.no_code

    def write_zip(path, data_members, file_members, text_members):
        with zipfile.ZipFile(path + ".part", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for member, data in sorted(data_members.items()):
                z.writestr(member, data)
            for member, p in sorted(file_members.items()):
                z.write(p, member)
            for member, text in sorted(text_members.items()):
                z.writestr(member, text)
        os.replace(path + ".part", path)

    if separate:
        write_zip(a.out, stage, {}, {})
        write_zip(code_zip_path(a.out), {}, files, extra)
    else:
        write_zip(a.out, stage, files, extra)
    json.dump(factsheet, open(a.out + ".factsheet.json", "w"), indent=1)
    errs, notes = validate(a.out, expected_for(sets, a.from_raw), a.layout, factsheet, None if a.no_code else a.model,
                           gt if a.gt else None, code_inside=a.code_inside)
    manifest.update({"zip_sha256": sha256(a.out), "zip_bytes": os.path.getsize(a.out), "factsheet": factsheet,
                     "code_zip": code_zip_path(a.out) if separate else None,
                     "code_zip_sha256": sha256(code_zip_path(a.out)) if separate else None,
                     "validation_errors": errs, "notes": notes, "seconds": round(time.time() - t0, 1)})
    json.dump(manifest, open(a.out + ".manifest.json", "w"), indent=1)
    report(errs, notes, a.out)


def inspect(sets, from_raw=False):
    """What the predictor will see per subject, read from the files: rates, trials, lengths, channels, stimulus names."""
    for name, d in sets.items():
        subs = find_subjects(d, from_raw)
        print(f"{name}: {len(subs)} subjects under {d}")
        for n, info in subs.items():
            n32, n128, src = trial_lengths(info)
            line = f"  subject {n}: {len(n32)} trials, {sum(n32) / lib.FS / 60:.1f} min, 128 Hz length from {src}"
            line += f", 128 Hz lengths {sorted(set(n128))}"
            odd = [t for t, (p, q) in enumerate(zip(n32, n128)) if q != 4 * p]
            if odd:
                line += f", trials {odd} have 128 Hz length != 4 x 32 Hz ({[(n128[t], n32[t]) for t in odd][:3]})"
            if info.get("rawstim") and info.get("raw"):
                nsub = [int(np.asarray(x).shape[0]) for x in cells(load_neural(info["raw"]).data)]
                line += ", dataSub lengths match dataStim" if nsub == n128 else f", dataSub lengths {nsub} differ from dataStim {n128}"
            if "pre" in info:
                nn = sio.loadmat(info["pre"], squeeze_me=True, struct_as_record=False, variable_names=["neural"])["neural"]
                st = sio.loadmat(info["stim"], squeeze_me=True, struct_as_record=False)["stim"]
                low = chan_labels(nn)
                miss = [c for c in CH58 if c.lower() not in low]
                line += (f", fs {nn.fs}/{st.fs} Hz, {len(low)} channels in file, {58 - len(miss)}/58 matched"
                         f"{' missing ' + str(miss) if miss else ''}, stim {[str(x) for x in np.atleast_1d(st.names)]}"
                         f", attendedStream {'present' if hasattr(nn, 'attendedStream') else 'absent'}")
            print(line, flush=True)


def report(errs, notes, path):
    for n in notes:
        print("note:", n)
    for e in errs:
        print("FAIL:", e)
    print(("VALID" if not errs else f"INVALID ({len(errs)} problems)") + f": {path}")
    if errs:
        sys.exit(1)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    main()
