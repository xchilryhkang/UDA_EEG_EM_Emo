"""SEED-IV: read the packed files and apply the fixed transform of protocol_v1.md section 1.2.

No split, no normalisation and no NaN filling here: these depend on the run (see splits.py and normalize.py).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataloader.base import EmotionData

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "seed4" / "seed4"
CLASS_NAMES = ("neutral", "sad", "fear", "happy")
HEAVY_EYE_COLS = [19, 21, 26, 29]  # heavy-tailed eye features


def load_seed4(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    with np.load(data_dir / "seed4_features.npz") as z:
        X_eeg, X_eye, y, has_eye = z["X_eeg"], z["X_eye"], z["y"].astype(np.int64), z["has_eye"]
    meta = pd.read_csv(data_dir / "seed4_meta.csv")

    expected = {"row": np.arange(len(y)), "label": y, "has_eye": has_eye}
    for column, values in expected.items():
        if not np.array_equal(meta[column], values):
            raise ValueError(f"seed4_meta.csv, column '{column}', does not line up with seed4_features.npz")

    heavy = X_eye[:, HEAVY_EYE_COLS]
    X_eye[:, HEAVY_EYE_COLS] = np.sign(heavy) * np.log1p(np.abs(heavy))

    # np.array(...) copies, because pandas may return read-only views
    subject, session, trial, window = (np.array(meta[c]) for c in ("subject", "session", "trial", "win_idx"))
    return EmotionData("seed4", CLASS_NAMES, X_eeg, X_eye, has_eye, y, subject, session, trial, window)
