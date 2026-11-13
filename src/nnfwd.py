"""NumPy forward pass of the neural encoders trained by nn_dec.py, so inference needs no PyTorch.
The EEG encoder's first layer reads EEG from t to t + 13 samples and every later layer reads only the past, and the
envelope encoder reads the 32 past samples, the same lookahead as the CCA decoder."""
import numpy as np
from scipy.special import erf

import lib

DILATIONS = (1, 2, 4, 8)  # nn_dec.Enc residual blocks


def gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _lagmat(w):
    """Torch Conv1d weight [out, in, k] -> matrix for lib.lagged columns ordered lag-major, channel-minor."""
    return np.ascontiguousarray(np.transpose(w, (2, 1, 0)).reshape(-1, w.shape[0]))


def export(sd, arch):
    """State dict of nn_dec.Enc (tensors) -> plain NumPy model."""
    g = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in sd.items()}
    m = {"arch": arch, "look": g["eeg0.weight"].shape[2] - 1, "past": g["env0.weight"].shape[2] - 1,
         "eeg0": (_lagmat(g["eeg0.weight"]), g["eeg0.bias"]), "env0": (_lagmat(g["env0.weight"]), g["env0.bias"]),
         "w": g["w"]}
    if arch == "deep":
        m["blocks"] = []
        i = 0
        while f"blocks.{i}.conv.weight" in g:
            w = g[f"blocks.{i}.conv.weight"]
            m["blocks"].append((_lagmat(w), g[f"blocks.{i}.conv.bias"], w.shape[2], DILATIONS[i]))
            i += 1
        m["eeg_out"] = (g["eeg_out.weight"][:, :, 0].T.copy(), g["eeg_out.bias"])
        m["env_blk"] = (_lagmat(g["env_blk.conv.weight"]), g["env_blk.conv.bias"], 3, 2)
        m["env_out"] = (g["env_out.weight"][:, :, 0].T.copy(), g["env_out.bias"])
    return m


def _causal(h, layer):
    W, b, k, d = layer
    return lib.lagged(h, [-(k - 1 - j) * d for j in range(k)]) @ W + b


def eeg(m, x):
    """x [T, C] preprocessed EEG -> [T, K]."""
    W, b = m["eeg0"]
    h = lib.lagged(np.asarray(x, np.float64), list(range(m["look"] + 1))) @ W + b
    if m["arch"] == "deep":
        h0 = h
        for blk in m["blocks"]:
            h = h + gelu(_causal(h, blk))
        W, b = m["eeg_out"]
        h = (h + h0) @ W + b
    return h


def env(m, f):
    """f [T, 2] envelope and onset of one stream (lib.stimfeat) -> [T, K]."""
    W, b = m["env0"]
    g = lib.lagged(np.asarray(f, np.float64), list(range(-m["past"], 1))) @ W + b
    if m["arch"] == "deep":
        W, b = m["env_out"]
        g = (g + gelu(_causal(gelu(g), m["env_blk"]))) @ W + b
    return g
