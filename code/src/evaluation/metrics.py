"""Scores of one person in one session. A run stores counts only; every metric follows from them."""
import numpy as np
import pandas as pd

METRICS = ["macro_f1", "acc", "bacc", "clip_acc"]
KEY = ["train_session", "target", "seed"]


def count(y, proba, trial):
    """[correct clips, clips, confusion matrix row by row (true, predicted)].

    A clip is decided by the mean log-probability of its windows.
    """
    n = proba.shape[1]
    confusion = np.bincount(n * y + proba.argmax(1), minlength=n * n)
    log_p = np.log(proba.astype(np.float64) + 1e-12)
    clips = np.unique(trial)
    hits = sum(log_p[trial == c].mean(0).argmax() == y[trial == c][0] for c in clips)
    return [int(hits), len(clips), *confusion.tolist()]


def cross_entropy_sum(y, proba):
    """[sum of -log p(true class) over the windows, number of windows]: the loss without averaging."""
    return [float(-np.log(proba[np.arange(len(y)), y].astype(np.float64) + 1e-12).sum()), len(y)]


def scores(counts):
    """counts: (N, 2 + n * n) rows of `count`. Returns one row of METRICS each."""
    counts = np.asarray(counts, float)
    n = round((counts.shape[1] - 2) ** 0.5)
    cm = counts[:, 2:].reshape(-1, n, n)
    tp, support, predicted = np.einsum("rcc->rc", cm), cm.sum(2), cm.sum(1)
    return pd.DataFrame({"macro_f1": (2 * tp / (support + predicted)).mean(1), "acc": tp.sum(1) / support.sum(1),
                         "bacc": (tp / support).mean(1), "clip_acc": counts[:, 0] / counts[:, 1]})


def score_table(runs, role):
    """All scores of one role ("val" or "test"): one row per run, session, person and epoch.

    Adds "loss" (mean cross-entropy per window) when every run stored it.
    """
    keys = [[r[k] for k in KEY] + row[:3] for r in runs.values() for row in r[role]]
    counts = [row[3:] for r in runs.values() for row in r[role]]
    table = pd.concat([pd.DataFrame(keys, columns=[*KEY, "session", "subject", "epoch"]), scores(counts)], axis=1)
    if runs and all(f"{role}_loss" in r for r in runs.values()):
        losses = [row for r in runs.values() for row in r[f"{role}_loss"]]
        if [row[:3] for row in losses] != [k[3:] for k in keys]:
            raise ValueError(f"{role}: the loss rows do not line up with the count rows")
        table["loss"] = [total / n for *_, total, n in losses]
    return table
