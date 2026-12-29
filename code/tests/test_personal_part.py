"""exp_phan_rieng.md helpers on invented data."""
import numpy as np

from src.evaluation.personal_part import fit_predict, group_means, partition, personal_part


def test_group_mean_leaves_the_person_out_and_skips_missing():
    x = np.arange(4, dtype=float).reshape(4, 1, 1, 1)  # persons 0..3 with values 0..3
    ok = np.ones((4, 1, 1), bool)
    assert np.allclose(group_means(x, ok)[:, 0, 0, 0], [2, 5 / 3, 4 / 3, 1])
    ok[3] = False
    assert np.allclose(group_means(x, ok)[:2, 0, 0, 0], [1.5, 1.0])


def test_personal_part_removes_a_scaled_copy_of_the_group():
    rng = np.random.default_rng(0)
    g = rng.normal(size=(24, 5))
    x = 0.4 * g + 1.0 + 0.01 * rng.normal(size=(24, 5))  # weaker than the group, nothing personal
    train = np.arange(24) < 20
    r = personal_part(x, g, train)
    assert np.abs(r).max() < 0.1
    assert np.abs(x - g).max() > 0.5  # plain subtraction would leave the shared part with the sign flipped


def test_partition_has_one_clip_per_label_in_every_fold():
    labels = np.repeat(np.arange(4), 6)
    fold = partition(labels, np.random.default_rng(1))
    for f in range(6):
        assert sorted(labels[fold == f]) == [0, 1, 2, 3]


def test_personal_part_is_at_chance_without_a_personal_style():
    """Persons share a label signal of different strength plus clip-specific noise: the personal part has no emotion."""
    rng = np.random.default_rng(2)
    labels = np.repeat(np.arange(4), 6)
    shared = rng.normal(size=(4, 20))[labels] + rng.normal(size=(24, 20))  # per clip, shared by everyone
    hits = []
    for _ in range(30):
        strength = rng.uniform(0.3, 1.5)
        x = strength * shared + rng.normal(size=(24, 20))
        g = shared + 0.3 * rng.normal(size=(24, 20))
        fold = partition(labels, rng)
        for f in range(6):
            train, test = fold != f, fold == f
            r = personal_part(x, g, train)
            hits.extend(fit_predict(r[train], labels[train], r[test]) == labels[test])
    assert abs(np.mean(hits) - 0.25) < 0.08


def test_ridge_part_removes_a_linear_map_of_the_group():
    from src.evaluation.personal_part import personal_part_ridge
    rng = np.random.default_rng(0)
    g = rng.normal(size=(60, 8))
    x = g @ rng.normal(size=(8, 3)) + 0.01 * rng.normal(size=(60, 3))
    train = np.arange(60) < 40
    assert np.abs(personal_part_ridge(x, g, train)).mean() < 0.05 * np.abs(x).mean()
