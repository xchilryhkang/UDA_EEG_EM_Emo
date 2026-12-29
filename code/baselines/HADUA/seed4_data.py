"""SEED-IV for HADUA: the packed features of this project, log transform of 4 heavy eye columns, z-score per
(person, session) (eye statistics on windows with eye only), missing eye values -> 0. Same as code/src/dataloader."""
from pathlib import Path

import numpy as np
import pandas as pd

HEAVY_EYE_COLS = [19, 21, 26, 29]


def find_data(path=None):
    """Folder holding seed4_features.npz: the given one, this project's code/data, or anywhere under /kaggle/input."""
    here = Path(__file__).resolve().parent
    candidates = [Path(path)] if path else [here.parents[1] / "data" / "seed4" / "seed4", *Path("/kaggle/input").glob("**/")]
    for c in candidates:
        if (c / "seed4_features.npz").exists():
            return c
    raise FileNotFoundError("seed4_features.npz not found; pass --data <folder>")


def zscore(x, ref):
    ref = ref.astype(np.float64)
    return ((x - ref.mean(0)) / (ref.std(0) + 1e-6)).astype(np.float32)


def load(path=None):
    """dict: eeg (N, 310), eye (N, 31), y, has_eye, subject, session, trial, window; rows as seed4_meta.csv."""
    folder = find_data(path)
    with np.load(folder / "seed4_features.npz") as z:
        eeg, eye, y, has_eye = z["X_eeg"], z["X_eye"].copy(), z["y"].astype(np.int64), z["has_eye"]
    meta = pd.read_csv(folder / "seed4_meta.csv")
    if not (np.array_equal(meta["row"], np.arange(len(y))) and np.array_equal(meta["label"], y)):
        raise ValueError("seed4_meta.csv does not line up with seed4_features.npz")
    heavy = eye[:, HEAVY_EYE_COLS]
    eye[:, HEAVY_EYE_COLS] = np.sign(heavy) * np.log1p(np.abs(heavy))
    d = {"y": y, "has_eye": has_eye, **{c: meta[c].to_numpy() for c in ("subject", "session", "trial")},
         "window": meta["win_idx"].to_numpy()}
    d["eeg"], d["eye"] = np.empty_like(eeg, np.float32), np.empty_like(eye, np.float32)
    for p, s in np.unique(np.stack([d["subject"], d["session"]], 1), axis=0):
        own = (d["subject"] == p) & (d["session"] == s)
        d["eeg"][own] = zscore(eeg[own], eeg[own])
        d["eye"][own] = np.nan_to_num(zscore(eye[own], eye[own & has_eye]), nan=0.0)
    return d
