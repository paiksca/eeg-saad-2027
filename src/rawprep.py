"""Python port of the band-pass and downsampling steps of the organizers' preprocessCND.m, for a test set that arrives
with raw CND files only. EEG and envelopes get a 2nd-order Butterworth 1-9 Hz band-pass with zero-phase filtfilt
(MATLAB padding: odd reflection over 3 x (filter length - 1) samples), then downsample() by fs/32 when that is an
integer. The bad-channel and bad-segment steps are dataset options in preprocessCND.m and are not ported.
filtfilt with the provided order is exempt from the 1 s rule once per pipeline (Data page).
Usage: rawprep.py <raw dataSub<N>.mat> <pre_dataSub<N>.mat>   compares this port with an official preprocessed file."""
import sys

import numpy as np
from scipy.signal import butter, filtfilt

FS_OUT = 32


def bandpass_down(x, fs):
    """x [T, C] at fs Hz -> [ceil(T / (fs / 32)), C] at 32 Hz."""
    if fs % FS_OUT:
        raise SystemExit(f"raw rate {fs} Hz is not a multiple of {FS_OUT} Hz; preprocessCND.m would call resample(), which is not ported")
    b, a = butter(2, [1 / (fs / 2), 9 / (fs / 2)], btype="bandpass")
    x = np.nan_to_num(np.asarray(x, np.float64), nan=0.0, posinf=0.0, neginf=0.0)  # filtfilt would spread a NaN over the trial
    if x.ndim == 1:
        x = x[:, None]
    y = filtfilt(b, a, x, axis=0, padtype="odd", padlen=3 * (max(len(a), len(b)) - 1))
    return y[:: int(fs // FS_OUT)]


if __name__ == "__main__":
    import scipy.io as sio
    raw = sio.loadmat(sys.argv[1], squeeze_me=True, struct_as_record=False)["neural"]
    pre = sio.loadmat(sys.argv[2], squeeze_me=True, struct_as_record=False)["neural"]
    worst = 0.0
    for t, (r, p) in enumerate(zip(np.atleast_1d(raw.data), np.atleast_1d(pre.data))):
        y, p = bandpass_down(r, float(raw.fs)), np.asarray(p, np.float64)
        assert y.shape == p.shape, (y.shape, p.shape)
        rel = np.abs(y - p).max() / np.abs(p).max()
        worst = max(worst, rel)
        print(f"EEG trial {t}: shape {y.shape}, max abs difference / max abs value {rel:.2e}")
    stim_raw, stim_pre = sys.argv[1].replace("dataSub", "dataStim"), sys.argv[2].replace("dataSub", "dataStim")
    sr = sio.loadmat(stim_raw, squeeze_me=True, struct_as_record=False)["stim"]
    sp = sio.loadmat(stim_pre, squeeze_me=True, struct_as_record=False)["stim"]
    dr, dp = np.asarray(sr.data, dtype=object), np.asarray(sp.data, dtype=object)
    for k in range(dr.shape[0]):
        for t in range(dr.shape[1]):
            y, p = bandpass_down(dr[k, t], float(sr.fs))[:, 0], np.asarray(dp[k, t], np.float64).ravel()
            y = y[: len(p)]
            rel = np.abs(y - p).max() / np.abs(p).max()
            worst = max(worst, rel)
    print(f"envelopes: {dr.shape[0]} streams x {dr.shape[1]} trials. Largest relative difference over EEG and envelopes {worst:.2e}")
