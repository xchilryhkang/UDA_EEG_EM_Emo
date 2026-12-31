"""Checks of the clip-swap experiment (baselines/HADUA/clip_swap), small and fast."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines" / "HADUA" / "clip_swap"))
import run_swap as S  # noqa: E402


@pytest.fixture(scope="module")
def d():
    return S.R.seed4_data.load()


def test_split(d):
    for k in range(1, 16):
        for j in (1, 2, 3):
            h = S.halves(d, k, j)
            assert sorted([*h[1], *h[2]]) == list(range(1, 25)) and all(np.array_equal(h[i], S.halves(d, 1 if k > 1 else 2, j)[i]) for i in h)
            for half in (1, 2):
                src, tgt = S.split(d, k, j, half)
                assert set(d["trial"][src]) == set(h[half]) and set(d["session"][src]) == {j}
                assert set(d["subject"][src]) == set(range(1, 16)) - {k}
                first = {c: d["y"][src][d["trial"][src] == c][0] for c in h[half]}
                assert np.bincount(list(first.values()), minlength=4).tolist() == [3] * 4
                assert set(d["subject"][tgt]) == {k} and set(d["session"][tgt]) == {j} and len(set(d["trial"][tgt])) == 24


def test_pairing():
    """A network that is right exactly on the clips of its own source: shared 100, new 0."""
    y = np.tile(range(4), 6)
    has = np.arange(24) // 4 % 2 == 0
    recs = [{"target": 1, "test_day": 1, "seed": 0, "half": h, "y": y.tolist(), "shared": s.tolist(), "guess": np.where(s, y, (y + 1) % 4).tolist()}
            for h, s in ((1, has), (2, ~has))]
    t = S.pair(recs)
    assert t.shared_f1[0] == t.shared_acc[0] == 100 and t.new_f1[0] == t.new_acc[0] == 0
    assert S.pair(recs[:1]).empty


def test_run(d, tmp_path):
    """Target labels change no guess; the guesses are those of run_seed4.scores."""
    (tmp_path / "preds").mkdir()
    a = S.R.parser().parse_args(["--epochs", "2"])
    rec = S.run_one(d, 3, 2, 1, 0, a, tmp_path)
    src, tgt = S.split(d, 3, 2, 1)
    logits = np.load(tmp_path / "preds" / "k03_j2_h1_seed0.npz")["logits"][-1]
    assert np.isclose(100 * np.mean(np.array(rec["guess"]) == rec["y"]), S.R.scores(logits, d["y"][tgt], d["trial"][tgt])["clip_acc"])
    assert sum(rec["shared"]) == 12
    fake = {**d, "y": d["y"].copy()}
    fake["y"][tgt] = 3 - fake["y"][tgt]
    assert S.run_one(fake, 3, 2, 1, 0, a, tmp_path)["guess"] == rec["guess"]
