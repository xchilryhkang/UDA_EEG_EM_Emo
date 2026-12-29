"""Mixed samples of sample1.md, section 2."""
import numpy as np
import pytest

from src.dataloader.mix import mix_subjects
from src.dataloader.splits import RunKey, build_sets, load_splits
from trainer.runner import run_once

SPLITS = load_splits()


@pytest.fixture(scope="module")
def train3(normalized):
    """Session 3 with target 3: person 15, who lacks eye data in clip 6, is a training person."""
    s = build_sets(normalized, SPLITS, RunKey(3, 3, 0))["train"]
    assert 15 in s.subject and not s.eye_mask.all()
    return s


def test_shape_labels_and_k(train3):
    m = mix_subjects(train3, np.random.default_rng(0))
    assert len(m) == len(train3) and m.X_eeg.shape == train3.X_eeg.shape and m.X_eye.shape == train3.X_eye.shape
    assert m.X_eeg.dtype == np.float32 and np.isfinite(m.X_eeg).all() and np.isfinite(m.X_eye).all()
    # every (clip, window) position appears 12 times, with the label of the clip
    pos = lambda s: sorted(zip(s.trial, s.window, s.y))
    assert pos(m) == pos(train3)
    single = m.subject >= 0
    assert abs(single.mean() - 4 / 11) < 0.02  # k = 1 at weight 4 of 11


def test_each_sample_is_the_mean_of_k_persons_at_its_window(train3):
    m = mix_subjects(train3, np.random.default_rng(1))
    for i in range(0, len(m), 997):
        here = np.flatnonzero((train3.trial == m.trial[i]) & (train3.window == m.window[i]))
        assert len(here) == 12
        if m.subject[i] >= 0:  # k = 1: the window itself
            j = np.flatnonzero(train3.row == m.row[i])[0]
            assert np.array_equal(m.X_eeg[i], train3.X_eeg[j]) and np.array_equal(m.X_eye[i], train3.X_eye[j])
        else:  # some subset of 2 or 4 of these 12 windows has this mean
            from itertools import combinations
            ok = any(np.allclose(train3.X_eeg[list(c)].mean(0), m.X_eeg[i], atol=1e-5)
                     and np.allclose(train3.X_eye[list(c)].mean(0), m.X_eye[i], atol=1e-5)
                     for k in (2, 4) for c in combinations(here, k))
            assert ok


def test_no_missing_eye_in_a_mix(train3):
    missing = train3.row[~train3.eye_mask]
    for seed in range(5):
        m = mix_subjects(train3, np.random.default_rng(seed))
        assert m.eye_mask[m.subject < 0].all()
        assert set(m.row[~m.eye_mask]) <= set(missing) and (m.subject[~m.eye_mask] == 15).all()
        # a mix at a window where person 15 lacks eye data never contains the zeros of person 15
        here = np.isin(m.trial, [6]) & (m.subject < 0)
        assert here.any()


def test_same_seed_same_samples_and_epochs_differ(train3):
    a, b = (mix_subjects(train3, np.random.default_rng(3)) for _ in range(2))
    assert np.array_equal(a.X_eeg, b.X_eeg) and np.array_equal(a.X_eye, b.X_eye)
    rng = np.random.default_rng(3)
    c, d = mix_subjects(train3, rng), mix_subjects(train3, rng)
    assert not np.array_equal(c.X_eeg, d.X_eeg)


def test_mixed_training_is_reproducible(normalized):
    config = {"model": "eeg_em", "model_args": {"eeg": "mlp"},
              "train": {"lr": 1e-3, "weight_decay": 1e-2, "batch_size": 256, "epochs": 2,
                        "mix": {"ks": [1, 2, 4], "weights": [4, 6, 1]}}, "seeds": [0]}
    plain = {**config, "train": {k: v for k, v in config["train"].items() if k != "mix"}}
    key = RunKey(1, 15, 0)
    a, b, c = (run_once(normalized, SPLITS, key, cfg, "cpu") for cfg in (config, config, plain))
    assert a["val"] == b["val"] and a["test"] == b["test"] and a["val"] != c["val"]


def test_across_clips_partners_obey_the_rules(train3):
    from src.dataloader.mix import draw_across_clips, mix_across_clips
    s = train3
    k, chosen = draw_across_clips(s, np.random.default_rng(5), (1, 2, 4), (4, 6, 1))
    assert np.array_equal(chosen[:, 0], np.arange(len(s))) and abs((k == 1).mean() - 4 / 11) < 0.02
    assert (k[~s.eye_mask] == 1).all()
    for i in range(len(s)):
        w = chosen[i, :k[i]]
        assert (chosen[i, k[i]:] == -1).all() and (s.y[w] == s.y[i]).all()
        assert len(set(s.subject[w])) == k[i] and len(set(s.trial[w])) == k[i]  # different persons and clips
        assert s.eye_mask[w[1:]].all()
    m = mix_across_clips(s, np.random.default_rng(5))  # same stream: the same windows, averaged
    for i in range(0, len(s), 97):
        w = chosen[i, :k[i]]
        assert np.allclose(m.X_eeg[i], s.X_eeg[w].mean(0), atol=1e-6) and np.allclose(m.X_eye[i], s.X_eye[w].mean(0), atol=1e-6)
    assert np.array_equal(m.y, s.y) and (m.subject[k > 1] == -1).all() and (m.subject[k == 1] == s.subject[k == 1]).all()
    assert m.eye_mask[k > 1].all()


def test_across_clips_is_reproducible_and_runs_in_training(normalized, train3):
    from src.dataloader.mix import mix_across_clips
    a, b = (mix_across_clips(train3, np.random.default_rng(3)) for _ in range(2))
    assert np.array_equal(a.X_eeg, b.X_eeg)
    config = {"model": "eeg_em", "model_args": {"eeg": "mlp"},
              "train": {"lr": 1e-4, "weight_decay": 1e-2, "batch_size": 256, "epochs": 2,
                        "mix": {"mode": "across_clips", "ks": [1, 2, 4], "weights": [4, 6, 1]}}, "seeds": [0]}
    key = RunKey(1, 15, 0)
    x, y = (run_once(normalized, SPLITS, key, config, "cpu") for _ in range(2))
    assert x["val"] == y["val"]
