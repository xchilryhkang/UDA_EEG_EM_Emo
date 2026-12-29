"""Samples that average several training persons at the same window of the same clip (sample1.md, section 2).

The input is already z-scored per person and session, and the average is not z-scored again.
"""
import numpy as np

from src.dataloader.splits import LabeledSet


def mix_subjects(s, rng, ks=(1, 2, 4), weights=(4, 6, 1)):
    """One epoch of mixed samples from the training set s, as many as s has windows.

    For every (clip, window) position, P samples are drawn, P = number of persons in s. Each sample draws k from ks with
    the given weights, then k different persons, and averages their EEG and their EM at that position. A person without
    eye data at that window is not drawn when k > 1. The label is the label of the clip. k = 1 keeps one window as is.
    Mixed samples have subject = -1 and row = -1; with k = 1 they keep the person and the row of the window used.
    """
    people = np.unique(s.subject)
    positions, w_of = np.unique(np.stack([s.trial, s.window], 1), axis=0, return_inverse=True)
    w_of = w_of.ravel()
    grid = np.full((len(positions), len(people)), -1)
    grid[w_of, np.searchsorted(people, s.subject)] = np.arange(len(s))
    if (grid < 0).any() or grid.size != len(s):
        raise ValueError("every person must have exactly one window at every (clip, window) position")

    n = len(s)
    sample_w = np.repeat(np.arange(len(positions)), len(people))
    p = np.asarray(weights, float) / np.sum(weights)
    k = rng.choice(np.asarray(ks), size=n, p=p)
    order = rng.random((n, len(people)))
    order[~s.eye_mask[grid[sample_w]] & (k > 1)[:, None]] = 2.0  # never among the first k
    chosen = np.take_along_axis(grid[sample_w], order.argsort(1), 1)  # (n, persons), positions in s
    if ((k > 1) & ~s.eye_mask[chosen[np.arange(n), np.maximum(k - 1, 0)]]).any():
        raise ValueError("not enough persons with eye data at a window")

    X_eeg = np.empty((n, s.X_eeg.shape[1]), np.float32)
    X_eye = np.empty((n, s.X_eye.shape[1]), np.float32)
    for value in np.unique(k):
        own = k == value
        X_eeg[own] = s.X_eeg[chosen[own, :value]].astype(np.float64).mean(1)
        X_eye[own] = s.X_eye[chosen[own, :value]].astype(np.float64).mean(1)
    first = chosen[:, 0]
    if not (s.y[chosen] == s.y[first][:, None]).all():
        raise ValueError("persons disagree on the label of a clip")
    single = k == 1
    return LabeledSet(X_eeg=X_eeg, X_eye=X_eye, eye_mask=np.where(single, s.eye_mask[first], True),
                      subject=np.where(single, s.subject[first], -1), session=s.session[first],
                      trial=s.trial[first], window=s.window[first], row=np.where(single, s.row[first], -1),
                      y=s.y[first])


def mix_across_clips(s, rng, ks=(1, 2, 4), weights=(4, 6, 1)):
    """Sample 2, option 1 (logs/progress.md, 2026-12-26): averages of windows with the same emotion from different clips
    and different persons. Every window of s is the anchor of one sample, so the class shares stay those of s.

    k is drawn from ks with the given weights; k - 1 more windows with the anchor's label are drawn, all from persons and
    clips that differ from each other and from the anchor, at any position in their clip. Windows without eye data are
    never drawn as partners, and an anchor without eye data stays single. No z-score afterwards.
    Mixed samples have subject, trial, window and row = -1; single ones keep those of their window.
    """
    k, chosen = draw_across_clips(s, rng, ks, weights)
    n = len(s)

    X_eeg = np.empty((n, s.X_eeg.shape[1]), np.float32)
    X_eye = np.empty((n, s.X_eye.shape[1]), np.float32)
    for value in np.unique(k):
        own = k == value
        X_eeg[own] = s.X_eeg[chosen[own, :value]].astype(np.float64).mean(1)
        X_eye[own] = s.X_eye[chosen[own, :value]].astype(np.float64).mean(1)
    single = k == 1
    keep = lambda a: np.where(single, a, -1)
    return LabeledSet(X_eeg=X_eeg, X_eye=X_eye, eye_mask=np.where(single, s.eye_mask, True), subject=keep(s.subject),
                      session=s.session.copy(), trial=keep(s.trial), window=keep(s.window), row=keep(s.row), y=s.y.copy())


def draw_across_clips(s, rng, ks, weights):
    """The windows of every sample of mix_across_clips: k (n,) and chosen (n, max(ks)), -1 past k; column 0 is the anchor."""
    n, width = len(s), max(ks)
    p = np.asarray(weights, float) / np.sum(weights)
    k = rng.choice(np.asarray(ks), size=n, p=p)
    k[~s.eye_mask] = 1
    chosen = np.full((n, width), -1)
    chosen[:, 0] = np.arange(n)
    pools = {c: np.flatnonzero((s.y == c) & s.eye_mask) for c in np.unique(s.y)}
    for j in range(1, width):
        todo = np.flatnonzero(k > j)
        for _ in range(1000):  # redraw the samples whose candidate repeats a person or a clip
            if not len(todo):
                break
            candidate = np.empty(len(todo), int)
            for c, pool in pools.items():
                own = s.y[todo] == c
                candidate[own] = pool[rng.integers(0, len(pool), own.sum())]
            taken = chosen[todo, :j]
            clash = ((s.subject[taken] == s.subject[candidate][:, None]) |
                     (s.trial[taken] == s.trial[candidate][:, None])).any(1)
            chosen[todo[~clash], j] = candidate[~clash]
            todo = todo[clash]
        else:
            raise ValueError("could not find partners from different persons and clips")
    return k, chosen


MIXERS = {"same_clip": mix_subjects, "across_clips": mix_across_clips}
