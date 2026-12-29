"""Who and which session belongs to which set: protocol_v2.md sections 1, 2 and 4, read from splits_v2.json."""
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

SPLITS_FILE = Path(__file__).resolve().parents[2] / "protocols" / "splits_v2.json"


@dataclass(frozen=True)
class RunKey:
    """One training run. It is evaluated on every session, which gives both arms (see results_of)."""
    train_session: int
    target: int
    seed: int = 0

    @property
    def stem(self):
        return f"train{self.train_session}_t{self.target:02d}_seed{self.seed}"


@dataclass(frozen=True)
class Result:
    """One score of a run. The epoch and hyperparameters are chosen on val_sessions of the validation subjects."""
    arm: str             # U: nobody in training saw the test clips; S: the training subjects saw them, with labels
    val_sessions: tuple
    test_session: int


@dataclass(frozen=True)
class Splits:
    subjects: dict  # target -> {"train": [...], "val": [...]}
    results: dict   # train session -> its Results


def load_splits(path=SPLITS_FILE):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    results = {}
    for arm in ("U", "S"):
        for r in spec["sessions"][arm]:
            results.setdefault(r["train"], []).append(Result(arm, tuple(r["val"]), r["test"]))
    return Splits({int(k): v for k, v in spec["subjects"].items()}, results)


def iter_keys(splits, train_sessions=None, targets=None, seeds=(0, 1, 2)):
    """Every run of an experiment. None means all."""
    for seed, session, target in product(seeds, train_sessions or splits.results, targets or splits.subjects):
        yield RunKey(session, target, seed)


@dataclass
class UnlabeledSet:
    X_eeg: np.ndarray     # (N, eeg_dim) float32
    X_eye: np.ndarray     # (N, eye_dim) float32
    eye_mask: np.ndarray  # (N,) bool, False: the eye features of this window are not reliable
    subject: np.ndarray   # (N,)
    session: np.ndarray   # (N,)
    trial: np.ndarray     # (N,) clip number, only meaningful within a session
    window: np.ndarray    # (N,) position of the window within the clip
    row: np.ndarray      # (N,) row in the dataset, to store with the predictions

    def __len__(self):
        return len(self.row)


@dataclass
class LabeledSet(UnlabeledSet):
    y: np.ndarray         # (N,) int64


def _select(data, subjects, session, labels=False):
    row = np.flatnonzero(np.isin(data.subject, subjects) & (data.session == session))
    columns = (data.X_eeg, data.X_eye, data.has_eye, data.subject, data.session, data.trial, data.window)
    parts = [c[row] for c in columns] + [row]
    return LabeledSet(*parts, data.y[row]) if labels else UnlabeledSet(*parts)


def build_sets(data, splits, key):
    """Only the training set carries labels.

    train: the 12 training subjects in the training session
    val:   {session: the 2 validation subjects}, for the two other sessions
    test:  {session: the target}, for all sessions. test[key.train_session] is also the unlabelled target data that
           may be used to adapt before the test session is seen.
    """
    if not data.normalized:
        raise ValueError("normalise the data first")
    people = splits.subjects[key.target]
    others = [s for s in splits.results if s != key.train_session]
    return {"train": _select(data, people["train"], key.train_session, labels=True),
            "val": {s: _select(data, people["val"], s) for s in others},
            "test": {s: _select(data, [key.target], s) for s in splits.results}}
