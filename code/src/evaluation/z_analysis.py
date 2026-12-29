"""Where the target sits in the z space, among the training persons watching the same unseen clip (logs/decisions.md,
2026-12-26, analysis of z for sample1.md). Pure functions: arrays in, numbers out."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def clip_means(z, person, clip, persons, clips):
    """Mean z per (person, clip): (len(persons), len(clips), dim); NaN where a person has no window of a clip."""
    out = np.full((len(persons), len(clips), z.shape[1]), np.nan)
    p_of, c_of = {p: i for i, p in enumerate(persons)}, {c: i for i, c in enumerate(clips)}
    for p in persons:
        for c in clips:
            own = (person == p) & (clip == c)
            if own.any():
                out[p_of[p], c_of[c]] = z[own].astype(np.float64).mean(0)
    return out


def distance_to_group(means, target_index):
    """Q1. means: clip_means. Returns per clip: d (target to the mean of the others), s (mean leave-one-out distance of
    the others to the mean of the rest of them) and r = d / s. Clips where the target has no window are NaN."""
    others = [i for i in range(len(means)) if i != target_index]
    d, s = [], []
    for c in range(means.shape[1]):
        group = means[others, c]
        group = group[~np.isnan(group).any(1)]
        target = means[target_index, c]
        if np.isnan(target).any() or len(group) < 3:
            d.append(np.nan), s.append(np.nan)
            continue
        d.append(np.linalg.norm(target - group.mean(0)))
        total = group.sum(0)
        s.append(np.mean([np.linalg.norm(g - (total - g) / (len(group) - 1)) for g in group]))
    d, s = np.array(d), np.array(s)
    return d, s, d / s


def clip_probe(z_train, clip_train, z_target, clip_target):
    """Q2. Accuracy on the target of a logistic regression that tells the clips apart, trained on the training persons.
    Call it with the clips of one emotion only, so that the emotion does not help."""
    scaler = StandardScaler().fit(z_train)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000).fit(scaler.transform(z_train), clip_train)
    return float((model.predict(scaler.transform(z_target)) == clip_target).mean())
