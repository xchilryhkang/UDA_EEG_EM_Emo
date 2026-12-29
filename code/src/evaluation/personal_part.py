"""Does the part of a person's signal that is not shared with the group carry emotion? (exp_phan_rieng.md)
Clip-level vectors, per-person logistic regression. Analysis only, not a method."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def clip_vectors(data):
    """Mean over the windows of every (person, session, clip): eeg (P, D, C, 310), eye (P, D, C, 31), eye_ok (P, D, C),
    labels (D, C), and the persons, sessions, clips in that order. Eye means use windows with eye data only."""
    persons, sessions, clips = (np.unique(a) for a in (data.subject, data.session, data.trial))
    eeg = np.zeros((len(persons), len(sessions), len(clips), data.X_eeg.shape[1]))
    eye = np.zeros((len(persons), len(sessions), len(clips), data.X_eye.shape[1]))
    ok = np.zeros((len(persons), len(sessions), len(clips)), bool)
    labels = np.zeros((len(sessions), len(clips)), int)
    for a, p in enumerate(persons):
        for b, d in enumerate(sessions):
            for c, t in enumerate(clips):
                own = (data.subject == p) & (data.session == d) & (data.trial == t)
                eeg[a, b, c] = data.X_eeg[own].astype(np.float64).mean(0)
                with_eye = own & data.has_eye
                ok[a, b, c] = with_eye.any()
                if ok[a, b, c]:
                    eye[a, b, c] = data.X_eye[with_eye].astype(np.float64).mean(0)
                labels[b, c] = data.y[own][0]
    return eeg, eye, ok, labels, persons, sessions, clips


def group_means(x, ok):
    """g[k] = mean over the other persons with ok at the same session and clip. x (P, D, C, F), ok (P, D, C)."""
    w = ok[..., None].astype(float)
    total, count = (x * w).sum(0), w.sum(0)
    return (total[None] - x * w) / np.maximum(count[None] - w, 1)


def personal_part(x, g, train):
    """r = x - (a + b g), a and b per feature, fitted on the rows `train` only (no labels). x, g: (N, F)."""
    xt, gt = x[train], g[train]
    gm, xm = gt.mean(0), xt.mean(0)
    var = ((gt - gm) ** 2).sum(0)
    b = np.where(var > 1e-12, ((gt - gm) * (xt - xm)).sum(0) / np.maximum(var, 1e-12), 0.0)
    a = xm - b * gm
    return x - (a + b * g)


def personal_part_ridge(x, g, train, alphas=np.logspace(-2, 4, 13)):
    """r = x - ridge(all of g -> x), fitted on the rows `train` only (no labels), alpha by leave-one-out error.
    Train rows get their leave-one-out residuals, so train and test residuals are on the same footing."""
    gm, xm = g[train].mean(0), x[train].mean(0)
    u, s, vt = np.linalg.svd(g[train] - gm, full_matrices=False)
    uty = u.T @ (x[train] - xm)
    best = None
    for a in alphas:
        d = s ** 2 / (s ** 2 + a)
        loo = (x[train] - xm - u @ (d[:, None] * uty)) / (1 - (u ** 2) @ d - 1 / train.sum())[:, None]
        if best is None or (loo ** 2).sum() < best[0]:
            best = (loo ** 2).sum(), a, loo
    _, a, loo = best
    r = x - xm - (g - gm) @ (vt.T @ ((s / (s ** 2 + a))[:, None] * uty))
    r[train] = loo
    return r


def fit_predict(x_train, y_train, x_test):
    return LogisticRegression(C=1.0, max_iter=5000).fit(x_train, y_train).predict(x_test)


def partition(labels, rng):
    """Folds of one session: fold f takes the f-th clip of every label in a random order. labels (C,) -> fold (C,)."""
    fold = np.empty(len(labels), int)
    for lab in np.unique(labels):
        own = np.flatnonzero(labels == lab)
        fold[rng.permutation(own)] = np.arange(len(own))
    return fold


def inputs(kind, x, g, train):
    if kind == "Goc":
        return x
    if kind == "Chung":
        return g
    if kind == "RiengR":
        return personal_part_ridge(x, g, train)
    return personal_part(x, g, train)
