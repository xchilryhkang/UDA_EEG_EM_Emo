"""Which windows belong to which set in one run: protocol_v1.md sections 2 and 3, inductive mode only.

Only row numbers are returned. Features are not touched here.
"""
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

FOLDS_FILE = Path(__file__).resolve().parents[2] / "protocols" / "archive" / "folds_v1.json"
VARIANTS = {"U": ("-",), "S": ("g1", "g2")}


@dataclass(frozen=True)
class RunKey:
    """Names one run. Arm U: the source never saw the test clips. Arm S: it did (two variants, averaged later)."""
    session: int
    target: int
    test_fold: str
    arm: str = "U"
    s_variant: str = "-"
    seed: int = 0

    def __post_init__(self):
        if self.s_variant not in VARIANTS.get(self.arm, ()):
            raise ValueError(f"arm {self.arm!r} with s_variant {self.s_variant!r} is not defined")

    @property
    def stem(self):
        arm = self.arm if self.s_variant == "-" else f"{self.arm}-{self.s_variant}"
        return f"{arm}_s{self.session}_t{self.target:02d}_f{self.test_fold}_seed{self.seed}"


@dataclass(frozen=True)
class Folds:
    clips: dict         # session -> fold name -> clip numbers
    val_subjects: dict  # target -> its source validation subjects


def load_folds(path=FOLDS_FILE):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    folds = Folds({int(s): f for s, f in spec["folds"].items()},
                  {int(k): v for k, v in spec["val_subjects"].items()})
    if any(len(f) != 3 for f in folds.clips.values()):
        raise ValueError("the protocol defines arms U and S for 3 folds per session")
    return folds


def iter_keys(folds, arms=("U",), sessions=None, targets=None, test_folds=None, seeds=(0, 1, 2)):
    """Every run of an experiment. None means all."""
    for seed, arm, session, target in product(seeds, arms, sessions or folds.clips, targets or folds.val_subjects):
        for test_fold, variant in product(test_folds or folds.clips[session], VARIANTS[arm]):
            yield RunKey(session, target, test_fold, arm, variant, seed)


def split_rows(data, folds, key):
    """Row numbers of src_train, src_val, tgt_unl and tgt_test."""
    clips = folds.clips[key.session]
    g1, g2 = (f for f in clips if f != key.test_fold)
    source_folds = {"-": (g1, g2), "g1": (key.test_fold, g1), "g2": (key.test_fold, g2)}[key.s_variant]
    val = folds.val_subjects[key.target]
    train = np.setdiff1d(data.subject, [key.target, *val])

    def rows(subjects, fold_names):
        wanted = [c for f in fold_names for c in clips[f]]
        return np.flatnonzero((data.session == key.session) & np.isin(data.subject, subjects)
                              & np.isin(data.trial, wanted))

    return {"src_train": rows(train, source_folds), "src_val": rows(val, source_folds),
            "tgt_unl": rows([key.target], (g1, g2)), "tgt_test": rows([key.target], (key.test_fold,))}
