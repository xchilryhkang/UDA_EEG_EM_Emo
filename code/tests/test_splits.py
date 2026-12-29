"""Checks 1, 2, 3 and 5 of protocol_v2.md section 6, on every run."""
import json
from dataclasses import fields

import numpy as np
import pytest

from src.dataloader.splits import SPLITS_FILE, Result, RunKey, build_sets, iter_keys, load_splits

SPLITS = load_splits()
SPEC = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
KEYS = list(iter_keys(SPLITS, seeds=(0,)))


@pytest.fixture(scope="module")
def runs(normalized):
    return {k: build_sets(normalized, SPLITS, k) for k in KEYS}


def test_number_of_runs_and_results():
    keys = list(iter_keys(SPLITS))
    assert len(keys) == len({k.stem for k in keys}) == 135
    arms = [r.arm for k in keys for r in SPLITS.results[k.train_session]]
    assert arms.count("U") == 270 and arms.count("S") == 135


def test_subjects(runs):
    for k, sets in runs.items():
        train, val = set(sets["train"].subject), {(k.target - 3) % 15 + 1, (k.target - 2) % 15 + 1}
        assert len(train) == 12 and train == set(SPEC["subjects"][str(k.target)]["train"])
        assert val == set(SPEC["subjects"][str(k.target)]["val"])
        assert all(set(s.subject) == val for s in sets["val"].values())
        assert all(set(s.subject) == {k.target} for s in sets["test"].values())
        assert not train & val and k.target not in train | val


def test_sessions(runs):
    for k, sets in runs.items():
        assert set(sets["train"].session) == {k.train_session}
        assert set(sets["val"]) == {1, 2, 3} - {k.train_session} and set(sets["test"]) == {1, 2, 3}
        for name in ("val", "test"):
            assert all(set(s.session) == {session} for session, s in sets[name].items())


def test_arms():
    for train_session, results in SPLITS.results.items():
        for r in results:
            if r.arm == "U":
                assert len(r.val_sessions) == 1 and {train_session, *r.val_sessions, r.test_session} == {1, 2, 3}
            else:
                assert r.test_session == train_session and set(r.val_sessions) == {1, 2, 3} - {train_session}
    assert SPLITS.results[1] == [Result("U", (2,), 3), Result("U", (3,), 2), Result("S", (2, 3), 1)]


def test_every_set_has_all_clips(data, runs):
    clips = np.arange(1, 25)
    for sets in runs.values():
        for s in (sets["train"], *sets["val"].values(), *sets["test"].values()):
            for person in np.unique(s.subject):
                assert np.array_equal(np.unique(s.trial[s.subject == person]), clips)
    for session, labels in SPEC["nhan_clip"].items():
        for clip, label in labels.items():
            assert set(data.y[(data.session == int(session)) & (data.trial == int(clip))]) == {label}


def test_only_training_data_have_labels(normalized, runs):
    for sets in runs.values():
        assert np.array_equal(sets["train"].y, normalized.y[sets["train"].row])
        for s in (*sets["val"].values(), *sets["test"].values()):
            assert "y" not in {f.name for f in fields(s)}


def test_features_match_their_rows(normalized, runs):
    names = {"X_eeg": "X_eeg", "X_eye": "X_eye", "eye_mask": "has_eye", "subject": "subject", "session": "session",
             "trial": "trial"}
    for k in (RunKey(1, 15), RunKey(3, 1)):
        for s in (runs[k]["train"], *runs[k]["val"].values(), *runs[k]["test"].values()):
            for mine, theirs in names.items():
                assert np.array_equal(getattr(s, mine), getattr(normalized, theirs)[s.row]), mine


def test_raw_data_are_rejected(data):
    with pytest.raises(ValueError, match="normalise"):
        build_sets(data, SPLITS, KEYS[0])
