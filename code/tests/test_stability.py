"""The check of point 1 on invented data: a stable personal map is found, a random one is not."""
import numpy as np

from scripts.check_stability import one_space


def world(stable, seed=0):
    rng = np.random.default_rng(seed)
    dim, clips, windows = 6, 8, 12
    signal = {t: rng.normal(size=(clips, windows, dim)) * 3 for t in (1, 2)}
    rows = []
    maps = {1: rng.normal(size=(dim, dim)), 2: rng.normal(size=(dim, dim))}
    if stable:
        maps[2] = maps[1]  # the target distorts the shared signal the same way on both sessions
    for t in (1, 2):
        for p in range(1, 14):
            for c in range(clips):
                for w in range(windows):
                    x = signal[t][c, w] + 0.3 * rng.normal(size=dim)
                    if p == 13:
                        x = signal[t][c, w] @ maps[t] + 2.0 + 0.3 * rng.normal(size=dim)
                    rows.append((p, t, c, w, x))
    person, session, clip, window = (np.array([r[k] for r in rows]) for k in range(4))
    x = np.stack([r[4] for r in rows]).astype(np.float32)
    return one_space(x, person, clip, window, session, 13, 1, 2, np.random.default_rng(seed))


def test_stable_map_is_found():
    out = world(stable=True)
    assert out["r_ridge"] < 0.5 * out["r_none"] and out["r_ridge"] < 0.5 * out["r_ridge_shuffled"]


def test_unstable_map_gives_no_gain_over_the_shuffled_control():
    out = world(stable=False)
    assert out["r_ridge"] > 0.5 * out["r_none"] or out["r_ridge"] > 0.7 * out["r_ridge_shuffled"]


def test_coral_matches_mean_and_covariance():
    from src.evaluation.stability import Coral
    rng = np.random.default_rng(3)
    group = rng.normal(size=(4000, 5)) @ rng.normal(size=(5, 5)) + 3
    person = rng.normal(size=(4000, 5)) @ rng.normal(size=(5, 5)) - 1
    moved = Coral(eps=0.0).fit(person, group).predict(person)
    assert np.allclose(moved.mean(0), group.mean(0), atol=1e-6)
    assert np.allclose(np.cov(moved, rowvar=False), np.cov(group, rowvar=False), atol=1e-6)


def test_procrustes_recovers_a_rotation_and_keeps_distances():
    from src.evaluation.stability import Procrustes
    rng = np.random.default_rng(4)
    x = rng.normal(size=(500, 6))
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    y = x @ q + 2.0
    f = Procrustes().fit(x, y)
    assert np.allclose(f.R, q, atol=1e-8) and np.allclose(f.predict(x), y, atol=1e-8)
    a, b = f.predict(x[:2])
    assert np.isclose(np.linalg.norm(a - b), np.linalg.norm(x[0] - x[1]))  # a rotation keeps distances
