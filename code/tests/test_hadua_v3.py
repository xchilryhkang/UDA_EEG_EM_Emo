"""Checks of protocol v3, section 10, for the HADUA runner (2 epochs, small and fast)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "baselines" / "HADUA"))
import run_seed4 as R  # noqa: E402


@pytest.fixture(scope="module")
def d():
    return R.seed4_data.load()


def run(d, tmp_path, *flags):
    (tmp_path / "preds").mkdir(exist_ok=True)
    rec = R.run_one(d, 3, 2, 0, R.parser().parse_args(["--epochs", "2", *flags]), tmp_path)
    return rec, np.load(tmp_path / "preds" / "k03_j2_seed0.npz")["logits"]


def test_split_and_clip_labels(d):
    file = next((CODE / "protocols").rglob("splits_v2.json"))
    labels = json.loads(file.read_text(encoding="utf-8"))["nhan_clip"]
    for k in range(1, 16):
        for j in (1, 2, 3):
            src, tgt = R.split(d, k, j)
            assert set(d["session"][src]) == {1, 2, 3} - {j} and set(d["session"][tgt]) == {j}
            assert set(d["subject"][src]) == set(range(1, 16)) - {k} and set(d["subject"][tgt]) == {k}
            src, tgt = R.split(d, k, j, seen=True)
            assert set(d["session"][src]) == set(d["session"][tgt]) == {j}
            assert set(d["subject"][src]) == set(range(1, 16)) - {k} and set(d["subject"][tgt]) == {k}
    for s in (1, 2, 3):
        for t in range(1, 25):
            want = labels[str(s)][str(t)] if isinstance(labels[str(s)], dict) else labels[str(s)][t - 1]
            assert set(d["y"][(d["session"] == s) & (d["trial"] == t)]) == {want}


def test_same_data_as_src(d, normalized):
    assert np.array_equal(d["eeg"], normalized.X_eeg) and np.array_equal(d["eye"], normalized.X_eye)


def test_target_labels_change_nothing_and_runs_repeat(d, tmp_path):
    rec, logits = run(d, tmp_path)
    fake = {**d, "y": d["y"].copy()}
    tgt = R.split(d, 3, 2)[1]
    fake["y"][tgt] = 3 - fake["y"][tgt]
    rec2, logits2 = run(fake, tmp_path)
    assert np.array_equal(logits, logits2) and rec["clip_confusion"] != rec2["clip_confusion"]


def test_last_epoch_is_scored(d, tmp_path):
    rec, logits = run(d, tmp_path)
    tgt = R.split(d, 3, 2)[1]
    assert rec["epochs"][-1] == 2 and rec["clip_f1"] == R.scores(logits[-1], d["y"][tgt], d["trial"][tgt])["clip_f1"]


def test_clip_score_is_mean_log_probability():
    p = np.array([[.6, .4, 0, 0], [.6, .4, 0, 0], [.001, .999, 0, 0]]) + 1e-9  # majority says 0, mean log says 1
    assert R.scores(np.log(p), np.array([1, 1, 1]), np.array([5, 5, 5]))["clip_acc"] == 100
