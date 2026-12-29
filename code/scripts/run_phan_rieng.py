"""exp_phan_rieng.md: does the personal part of the signal carry emotion? Analysis only, not a method.
  python -m scripts.run_phan_rieng --jobs 4        -> outputs/analysis_phan_rieng_v2/
v2 adds RiengR: the personal part after removing a ridge map from all group features (2026-12-28).
"""
import argparse
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")  # one BLAS thread per process: 4 processes with many threads each ran ~10x slower
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.evaluation.personal_part import clip_vectors, fit_predict, group_means, inputs, partition
from src.evaluation.stats import interval
from src.utils.io import OUTPUTS_DIR

KINDS, SETS = ["Goc", "Chung", "Rieng", "RiengR"], ["EEG", "Mat", "EEG + mat"]
S = None  # per process: {set: (x, g, ok)}, labels (D, C)


def init():
    global S
    eeg, eye, ok, labels, *_ = clip_vectors(normalize(load_seed4()))
    full = np.ones_like(ok)
    ge, gm = group_means(eeg, full), group_means(eye, ok)
    S = {"EEG": (eeg, ge, full), "Mat": (eye, gm, ok),
         "EEG + mat": (np.concatenate([eeg, eye], -1), np.concatenate([ge, gm], -1), ok)}, labels


def splits(labels, folds):
    """(session, train mask, test mask) over the stacked clips of all sessions: A from folds[d], B = leave a session out."""
    D, C = labels.shape
    sess = np.repeat(np.arange(D), C)
    a = [("A", d, p, (sess == d) & (fold_d != f), (sess == d) & (fold_d == f))
         for d in range(D) for p, fold in enumerate(folds[d]) for f in range(fold.max() + 1)
         for fold_d in [np.tile(fold, D)]]
    b = [("B", d, 0, sess != d, sess == d) for d in range(D)]
    return a + b


def person_scores(k, labels, folds, kinds=KINDS):
    """Clip accuracy of person k: {(part, set, kind): (mean accuracy, hits per label, clips per label)}."""
    feats, _ = S
    y = labels.ravel()
    out = {}
    for name, (X, G, ok) in feats.items():
        x_all, g_all, ok_all = X[k].reshape(len(y), -1), G[k].reshape(len(y), -1), ok[k].ravel()
        for kind in kinds:
            acc, hits = {}, {"A": np.zeros((2, 4)), "B": np.zeros((2, 4))}
            for part, d, p, train, test in splits(labels, folds):
                train, test = train & ok_all, test & ok_all
                x = inputs(kind, x_all, g_all, train)
                hit = fit_predict(x[train], y[train], x[test]) == y[test]
                acc.setdefault((part, d, p), []).append(hit)
                np.add.at(hits[part][0], y[test], hit)
                np.add.at(hits[part][1], y[test], 1)
            for part in ("A", "B"):
                runs = [np.concatenate(h).mean() for key, h in acc.items() if key[0] == part]
                out[(part, name, kind)] = (np.mean(runs), hits[part])
    return out


def null_score(seed, n):
    """One shuffle of clip labels within each session, the same for every person: mean Rieng accuracy over persons."""
    rng = np.random.default_rng([seed, 99])
    fake = np.stack([rng.permutation(l) for l in S[1]])
    folds = [[partition(l, rng)] for l in fake]
    per = [person_scores(k, fake, folds, ["Rieng", "RiengR"]) for k in range(n)]
    return {key: np.mean([p[key][0] for p in per]) for key in per[0]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--shuffles", type=int, default=200)
    args = ap.parse_args()
    init()
    n, labels = S[0]["EEG"][0].shape[0], S[1]
    rng = np.random.default_rng(0)
    folds = [[partition(l, rng) for _ in range(20)] for l in labels]  # 20 partitions, the same for every person
    with ProcessPoolExecutor(args.jobs, initializer=init) as pool:
        obs = list(pool.map(person_scores, range(n), [labels] * n, [folds] * n))
        null = list(pool.map(null_score, range(args.shuffles), [n] * args.shuffles))
    rows = []
    for part in ("A", "B"):
        for name in SETS:
            for kind in KINDS:
                acc = np.array([o[(part, name, kind)][0] for o in obs])
                hits = sum(o[(part, name, kind)][1] for o in obs)
                lo, hi = interval(acc)
                row = dict(part=part, set=name, kind=kind, mean=100 * acc.mean(), lo=100 * lo, hi=100 * hi,
                           above_25=int((acc > 0.25).sum()), **{f"emo{c}": 100 * hits[0, c] / hits[1, c] for c in range(4)})
                if kind.startswith("Rieng"):
                    nul = np.array([z[(part, name, kind)] for z in null])
                    row.update(p=(1 + (nul >= acc.mean()).sum()) / (1 + len(nul)), null_mean=100 * nul.mean())
                rows.append(row)
    t = pd.DataFrame(rows)
    out = OUTPUTS_DIR / "analysis_phan_rieng_v2"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "summary.csv", index=False)
    text = t.round(3).to_string(index=False)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
