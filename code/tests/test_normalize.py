"""Checks of the per-person z-score (protocol_v1.md section 4)."""
from dataclasses import fields, replace

import numpy as np
import pytest

from src.dataloader.normalize import build_splits
from src.dataloader.splits import RunKey, iter_keys, load_folds, split_rows

FOLDS = load_folds()
# Session 3 with target 15: the faulty clip 6 is a test clip in fold B, and an unlabelled training clip in A and C.
# Target 1: person 15 is a source person.
KEYS = [k for k in iter_keys(FOLDS, arms=("U", "S"), sessions=[3], targets=[1, 15], seeds=(0,))]


@pytest.fixture(scope="module")
def runs(data):
    rows = {k: split_rows(data, FOLDS, k) for k in KEYS}
    return {k: (r, build_splits(data, r)) for k, r in rows.items()}


def test_shapes_and_finite(data, runs):
    for rows, splits in runs.values():
        for name, s in splits.items():
            assert s.X_eeg.shape == (len(rows[name]), 310) and s.X_eye.shape == (len(rows[name]), 31)
            assert s.X_eeg.dtype == s.X_eye.dtype == np.float32
            assert np.isfinite(s.X_eeg).all() and np.isfinite(s.X_eye).all()
            assert np.array_equal(s.eye_mask, data.has_eye[rows[name]])


def test_target_has_no_labels(data, runs):
    for rows, splits in runs.values():
        assert "y" not in {f.name for t in ("tgt_unl", "tgt_test") for f in fields(splits[t])}
        assert np.array_equal(splits["src_train"].y, data.y[rows["src_train"]])


def test_each_person_has_mean_0_and_sd_1(runs):
    for _, splits in runs.values():
        for name in ("src_train", "src_val", "tgt_unl"):
            s = splits[name]
            for person in np.unique(s.subject):
                own = s.subject == person
                for x in (s.X_eeg[own], s.X_eye[own & s.eye_mask]):
                    assert np.abs(x.mean(0)).max() < 1e-3 and np.abs(x.std(0) - 1).max() < 1e-2


def test_test_clips_do_not_influence_training_data(data):
    """Corrupt the test windows of the target: the other sets must not change, and the test set must change by the
    statistics of tgt_unl only."""
    rows = split_rows(data, FOLDS, RunKey(3, 1, "A"))
    eeg, eye = data.X_eeg.copy(), data.X_eye.copy()
    eeg[rows["tgt_test"]] += 1000
    eye[rows["tgt_test"]] += 1000
    before, after = build_splits(data, rows), build_splits(replace(data, X_eeg=eeg, X_eye=eye), rows)
    for name in ("src_train", "src_val", "tgt_unl"):
        assert np.array_equal(before[name].X_eeg, after[name].X_eeg)
        assert np.array_equal(before[name].X_eye, after[name].X_eye)
    shift = 1000 / (data.X_eeg[rows["tgt_unl"]].astype(np.float64).std(0) + 1e-6)
    assert np.allclose(after["tgt_test"].X_eeg - before["tgt_test"].X_eeg, shift, rtol=1e-3)


def test_faulty_clip(data):
    """Only the NaN cells become 0, the other eye values stay, and the windows are masked."""
    rows = split_rows(data, FOLDS, RunKey(3, 15, "B"))
    test = build_splits(data, rows)["tgt_test"]
    bad = ~test.eye_mask
    assert bad.sum() == 26 and set(test.trial[bad]) == {6}
    was_nan = np.isnan(data.X_eye[rows["tgt_test"]][bad])
    assert (was_nan.sum(1) == 8).all() and (test.X_eye[bad][was_nan] == 0).all()
    assert (test.X_eye[bad][~was_nan] != 0).all()


def test_raw_data_is_unchanged(data, csmm_data, runs):
    assert np.array_equal(data.X_eeg, csmm_data.X_eeg)
    assert np.array_equal(data.X_eye, csmm_data.X_eye, equal_nan=True)


def test_same_features_as_csmm(runs, csmm, csmm_data):
    for k, (_, splits) in runs.items():
        other = csmm.build_splits(csmm_data, csmm.RunKey("csmm", k.arm, "inductive", k.s_variant, k.session, k.target,
                                                         k.test_fold, k.seed))
        for name, theirs in zip(("src_train", "src_val", "tgt_unl", "tgt_test"), other):
            for f in fields(splits[name]):
                assert np.array_equal(getattr(splits[name], f.name), getattr(theirs, f.name)), (k, name, f.name)
