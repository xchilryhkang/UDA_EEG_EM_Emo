"""Z-score per person, protocol_v1.md section 4: from row numbers (splits.py) to features ready for batching."""
from dataclasses import dataclass

import numpy as np


@dataclass
class UnlabeledSplit:
    X_eeg: np.ndarray     # (N, eeg_dim) float32
    X_eye: np.ndarray     # (N, eye_dim) float32, NaN replaced by 0
    eye_mask: np.ndarray  # (N,) bool, False: the eye features of this window are not reliable
    subject: np.ndarray   # (N,)
    trial: np.ndarray     # (N,) clip number

    def __len__(self):
        return len(self.X_eeg)


@dataclass
class Split(UnlabeledSplit):
    y: np.ndarray         # (N,) int64


def zscore(x, reference):
    """Z-score x with the mean and standard deviation of reference."""
    reference = reference.astype(np.float64)
    return ((x - reference.mean(0)) / (reference.std(0) + 1e-6)).astype(np.float32)


def _normalise_person(data, rows, stat_rows):
    """Features of one person's rows, with statistics from stat_rows. Windows without eye data give no eye statistics."""
    seen = stat_rows[data.has_eye[stat_rows]]
    eye = zscore(data.X_eye[rows], data.X_eye[seen])
    return zscore(data.X_eeg[rows], data.X_eeg[stat_rows]), np.nan_to_num(eye, nan=0.0)


def _source_split(data, rows):
    """Each source person uses their own windows in this set."""
    eeg = np.empty((len(rows), data.X_eeg.shape[1]), np.float32)
    eye = np.empty((len(rows), data.X_eye.shape[1]), np.float32)
    for person in np.unique(data.subject[rows]):
        own = data.subject[rows] == person
        eeg[own], eye[own] = _normalise_person(data, rows[own], rows[own])
    return Split(eeg, eye, data.has_eye[rows], data.subject[rows], data.trial[rows], data.y[rows])


def _target_split(data, rows, stat_rows):
    eeg, eye = _normalise_person(data, rows, stat_rows)
    return UnlabeledSplit(eeg, eye, data.has_eye[rows], data.subject[rows], data.trial[rows])


def build_splits(data, rows):
    """rows: output of split_rows. Both target sets use the statistics of tgt_unl, and carry no labels."""
    return {"src_train": _source_split(data, rows["src_train"]),
            "src_val": _source_split(data, rows["src_val"]),
            "tgt_unl": _target_split(data, rows["tgt_unl"], rows["tgt_unl"]),
            "tgt_test": _target_split(data, rows["tgt_test"], rows["tgt_unl"])}
