"""SEED-IV loading, splits and normalisation, following code/protocols/protocol_v1.md (sections 1-4)."""
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Inside the project (code/baselines/CSMM) share code/data, code/outputs, ...; a stand-alone clone uses its own folders.
CODE_DIR = HERE.parent.parent if (HERE.parent.parent / "protocols").is_dir() else HERE
DATA_DIR = CODE_DIR / "data" / "seed4" / "seed4"
FOLDS_FILE = HERE / "protocols" / "folds_v1.json"

SESSIONS, TARGETS, FOLDS, SEEDS = (1, 2, 3), tuple(range(1, 16)), ("A", "B", "C"), (0, 1, 2)
ARMS, MODES = ("U", "S"), ("inductive", "transductive")
HEAVY_EYE_COLS = [19, 21, 26, 29]
N_CLASSES = 4


@dataclass(frozen=True)
class RunKey:
    method: str
    arm: str
    mode: str
    s_variant: str  # "-" for arm U; "g1" or "g2" for arm S
    session: int
    target: int
    test_fold: str
    seed: int

    @property
    def stem(self):
        v = "" if self.s_variant == "-" else f"-{self.s_variant}"
        return f"{self.method}_{self.arm}{v}_{self.mode}_s{self.session}_t{self.target:02d}_f{self.test_fold}_seed{self.seed}"


@dataclass
class UnlabeledSplit:
    X_eeg: np.ndarray    # (N, 310)
    X_eye: np.ndarray    # (N, 31), NaN already replaced by 0
    eye_mask: np.ndarray  # (N,) bool
    subject: np.ndarray
    trial: np.ndarray

    def __len__(self):
        return len(self.X_eeg)


@dataclass
class Split(UnlabeledSplit):
    y: np.ndarray


class Seed4:
    """Raw features after the fixed transform of section 1.2, plus the fixed folds."""

    def __init__(self, data_dir=DATA_DIR, folds_file=FOLDS_FILE):
        data_dir = Path(data_dir)
        with np.load(data_dir / "seed4_features.npz") as z:
            self.X_eeg, self.X_eye = z["X_eeg"], z["X_eye"].copy()
            self.y, self.has_eye = z["y"].astype(np.int64), z["has_eye"]
        meta = pd.read_csv(data_dir / "seed4_meta.csv")
        if not (np.array_equal(meta["row"], np.arange(len(self.y))) and np.array_equal(meta["label"], self.y)):
            raise ValueError("seed4_meta.csv does not line up with seed4_features.npz")
        self.subject, self.session, self.trial = (meta[c].to_numpy() for c in ("subject", "session", "trial"))

        heavy = self.X_eye[:, HEAVY_EYE_COLS]
        self.X_eye[:, HEAVY_EYE_COLS] = np.sign(heavy) * np.log1p(np.abs(heavy))

        spec = json.loads(Path(folds_file).read_text(encoding="utf-8"))
        self.folds = {int(s): f for s, f in spec["folds"].items()}
        self.val_subjects = {int(k): v for k, v in spec["val_subjects"].items()}

    def clips(self, session, folds):
        return [c for f in folds for c in self.folds[session][f]]


def iter_keys(method, arms=ARMS, modes=MODES, sessions=SESSIONS, targets=TARGETS, folds=FOLDS, seeds=SEEDS):
    for seed, arm, mode, s, k, f in product(seeds, arms, modes, sessions, targets, folds):
        for v in ("-",) if arm == "U" else ("g1", "g2"):
            yield RunKey(method, arm, mode, v, s, k, f, seed)


def split_rows(data, key):
    """Row indices of the four sets of section 3.2."""
    g = dict(zip(("g1", "g2"), (f for f in FOLDS if f != key.test_fold)))
    others = tuple(g.values())
    src_folds = others if key.arm == "U" else (key.test_fold, g[key.s_variant])
    unl_folds = others if key.mode == "inductive" else FOLDS
    val = data.val_subjects[key.target]
    train = [p for p in TARGETS if p != key.target and p not in val]

    def rows(subjects, folds):
        return np.flatnonzero((data.session == key.session) & np.isin(data.subject, subjects)
                              & np.isin(data.trial, data.clips(key.session, folds)))

    return {"src_train": rows(train, src_folds), "src_val": rows(val, src_folds),
            "tgt_unl": rows([key.target], unl_folds), "tgt_test": rows([key.target], (key.test_fold,))}


def zscore_stats(x):
    x = x.astype(np.float64)
    return x.mean(0), x.std(0)


def zscore_apply(x, stats):
    mu, sd = stats
    return ((x - mu) / (sd + 1e-6)).astype(np.float32)


def _normalise(data, rows, stat_rows):
    """Z-score `rows` of ONE person with statistics from `stat_rows` (section 4)."""
    eeg = zscore_apply(data.X_eeg[rows], zscore_stats(data.X_eeg[stat_rows]))
    seen = stat_rows[data.has_eye[stat_rows]]
    eye = zscore_apply(data.X_eye[rows], zscore_stats(data.X_eye[seen]))
    return eeg, np.nan_to_num(eye, nan=0.0)


def _source_split(data, rows):
    eeg = np.empty((len(rows), data.X_eeg.shape[1]), np.float32)
    eye = np.empty((len(rows), data.X_eye.shape[1]), np.float32)
    for p in np.unique(data.subject[rows]):
        m = data.subject[rows] == p
        eeg[m], eye[m] = _normalise(data, rows[m], rows[m])
    return Split(eeg, eye, data.has_eye[rows], data.subject[rows], data.trial[rows], data.y[rows])


def _target_split(data, rows, stat_rows):
    eeg, eye = _normalise(data, rows, stat_rows)
    return UnlabeledSplit(eeg, eye, data.has_eye[rows], data.subject[rows], data.trial[rows])


def build_splits(data, key):
    """Returns (src_train, src_val, tgt_unl, tgt_test, test_rows). Target splits carry no labels."""
    r = split_rows(data, key)
    return (_source_split(data, r["src_train"]), _source_split(data, r["src_val"]),
            _target_split(data, r["tgt_unl"], r["tgt_unl"]),
            _target_split(data, r["tgt_test"], r["tgt_unl"]), r["tgt_test"])
