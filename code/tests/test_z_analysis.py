"""The measures of the z analysis on invented points."""
import numpy as np

from src.evaluation.z_analysis import clip_means, clip_probe, distance_to_group


def test_clip_means_and_missing_clip():
    z = np.array([[1.0, 0], [3, 0], [0, 2], [5, 5]])
    person, clip = np.array([1, 1, 1, 2]), np.array([7, 7, 8, 7])
    m = clip_means(z, person, clip, [1, 2], [7, 8])
    assert np.allclose(m[0, 0], [2, 0]) and np.allclose(m[0, 1], [0, 2]) and np.allclose(m[1, 0], [5, 5])
    assert np.isnan(m[1, 1]).all()


def test_ratio_is_one_for_a_typical_member_and_scale_free():
    rng = np.random.default_rng(0)
    group = rng.normal(size=(12, 1, 8))
    near = np.concatenate([group, group.mean(0, keepdims=True)])  # the target sits on the mean
    far = np.concatenate([group, group.mean(0, keepdims=True) + 10])
    (_, _, r_near), (_, _, r_far) = distance_to_group(near, 12), distance_to_group(far, 12)
    assert r_near[0] < 1e-9 and r_far[0] > 3
    # every point scaled by 0.1: d and s shrink, r stays
    d, s, r = distance_to_group(far, 12)
    d2, s2, r2 = distance_to_group(0.1 * far, 12)
    assert np.isclose(d2[0], 0.1 * d[0]) and np.isclose(s2[0], 0.1 * s[0]) and np.isclose(r2[0], r[0])
    # a member of the group held out as the target has a ratio near 1 on average
    many = rng.normal(size=(13, 400, 8))
    assert abs(np.nanmean(distance_to_group(many, 12)[2]) - 1) < 0.1


def test_target_without_a_clip_and_group_with_a_missing_person():
    m = np.random.default_rng(1).normal(size=(13, 2, 4))
    m[12, 1] = np.nan  # target lacks clip 2
    m[3, 0] = np.nan   # one training person lacks clip 1
    d, s, r = distance_to_group(m, 12)
    assert np.isfinite(r[0]) and np.isnan(r[1])


def test_probe_finds_separated_clips_and_not_random_ones():
    rng = np.random.default_rng(2)
    clip = np.repeat(np.arange(6), 50)
    centres = rng.normal(scale=5, size=(6, 8))
    z = centres[clip] + rng.normal(size=(300, 8))
    assert clip_probe(z, clip, centres[clip] + rng.normal(size=(300, 8)), clip) > 0.9
    noise = rng.normal(size=(300, 8))
    assert clip_probe(noise, clip, rng.normal(size=(300, 8)), clip) < 0.35
