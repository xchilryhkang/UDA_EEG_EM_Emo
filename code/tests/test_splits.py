"""Leakage checks of protocol_v1.md section 8, on every combination of session, target, fold and arm."""
import numpy as np
import pytest

from src.dataloader.splits import RunKey, iter_keys, load_folds, split_rows

FOLDS = load_folds()
KEYS = list(iter_keys(FOLDS, arms=("U", "S"), seeds=(0,)))


@pytest.fixture(scope="module")
def splits(data):
    return {k: split_rows(data, FOLDS, k) for k in KEYS}


def test_number_of_runs():
    assert len(list(iter_keys(FOLDS))) == 405 and len(list(iter_keys(FOLDS, arms=("S",)))) == 810
    everything = list(iter_keys(FOLDS, arms=("U", "S")))
    assert len({k.stem for k in everything}) == len(everything)


def test_folds_cover_every_clip_once_and_are_balanced(data):
    for session, folds in FOLDS.clips.items():
        m = data.session == session
        assert sorted(c for f in folds.values() for c in f) == sorted(set(data.trial[m]))
        for clips in folds.values():
            labels = [data.y[m & (data.trial == c)][0] for c in clips]
            assert np.bincount(labels).tolist() == [2, 2, 2, 2]


def test_subjects(data, splits):
    for k, r in splits.items():
        who = {name: set(data.subject[rows]) for name, rows in r.items()}
        assert who["tgt_unl"] == who["tgt_test"] == {k.target}
        assert len(who["src_train"]) == 12 and who["src_val"] == set(FOLDS.val_subjects[k.target])
        assert not who["src_train"] & who["src_val"]
        assert k.target not in who["src_train"] | who["src_val"]


def test_clips(data, splits):
    for k, r in splits.items():
        assert all((data.session[rows] == k.session).all() for rows in r.values())
        clips = {name: set(data.trial[rows]) for name, rows in r.items()}
        test = set(FOLDS.clips[k.session][k.test_fold])
        assert clips["tgt_test"] == test
        assert len(clips["src_train"]) == 16 and clips["src_train"] == clips["src_val"]
        assert not clips["tgt_unl"] & test and len(clips["tgt_unl"]) == 16
        if k.arm == "U":
            assert not clips["src_train"] & test
        else:
            assert test < clips["src_train"]


def test_every_class_is_present(data, splits):
    for r in splits.values():
        assert all(set(data.y[rows]) == {0, 1, 2, 3} for rows in r.values())


def test_target_sets_do_not_depend_on_the_arm(splits):
    first = {}
    for k, r in splits.items():
        ref = first.setdefault((k.session, k.target, k.test_fold), r)
        assert np.array_equal(r["tgt_test"], ref["tgt_test"]) and np.array_equal(r["tgt_unl"], ref["tgt_unl"])


def test_undefined_arms_are_rejected():
    for arm, variant in (("U", "g1"), ("S", "-"), ("X", "-")):
        with pytest.raises(ValueError):
            RunKey(1, 1, "A", arm, variant)


def test_same_splits_as_csmm(splits, csmm, csmm_data):
    for k, r in splits.items():
        other = csmm.split_rows(csmm_data, csmm.RunKey("csmm", k.arm, "inductive", k.s_variant, k.session, k.target,
                                                       k.test_fold, k.seed))
        assert r.keys() == other.keys() and all(np.array_equal(r[n], other[n]) for n in r), k
