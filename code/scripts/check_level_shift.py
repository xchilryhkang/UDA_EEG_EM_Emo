"""Emotion-level shift ceiling on validation persons, network A, no training (logs/decisions.md, 2026-12-28).
  python -m scripts.check_level_shift eeg1_mlp_em_lr1e-4 --jobs 4   -> outputs/analysis_z/level_shift_<name>/
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from scripts.analyze_z import fusion_z, results_of
from scripts.check_stage2_val import classify
from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.dataloader.splits import load_splits
from src.evaluation.personal_part import partition
from src.evaluation.stats import interval
from src.models import build_model
from src.utils.io import OUTPUTS_DIR, load_config

KINDS, PARTITIONS = ["none", "shift", "shuffled"], 5
_data = None


def levels(x, person, clip, label):
    """Mean per (person, clip), then per emotion: (4, F)."""
    keys = pd.MultiIndex.from_arrays([person, clip])
    m = pd.DataFrame(x).groupby(keys).mean()
    lab = pd.Series(label, index=keys).groupby(level=[0, 1]).first().loc[m.index]
    return m.groupby(lab.values).mean().loc[range(4)].values


def shift(x, L, M):
    C, T = L - L.mean(0), (M - M.mean(0)) - (L - L.mean(0))
    return x + (x - L.mean(0)) @ np.linalg.pinv(C, rcond=1e-8) @ T + M.mean(0) - L.mean(0)


def check_run(name, stem, run, epoch_for_session):
    global _data
    torch.set_num_threads(1)
    if _data is None:
        d = normalize(load_seed4())
        _data = d, load_splits(), np.concatenate([d.X_eeg, d.X_eye], 1).astype(np.float64)
    data, splits, X = _data
    folder = OUTPUTS_DIR / name
    weights, model = torch.load(folder / "runs" / stem / "weights.pt"), build_model(load_config(folder / "config.yaml"))
    i, people, E = run["train_session"], splits.subjects[run["target"]], data.X_eeg.shape[1]
    group = np.isin(data.subject, people["train"]) & (data.session == i) & data.has_eye
    M = levels(X[group], data.subject[group], data.trial[group], data.y[group])
    predict = lambda x: classify(model, fusion_z(model, x[:, :E].astype(np.float32), x[:, E:].astype(np.float32)))
    rows = []
    for h, epoch in epoch_for_session.items():
        model.load_state_dict(weights[epoch])
        for v in people["val"]:
            own = np.flatnonzero((data.subject == v) & (data.session == h))
            x, y, clip, eye = X[own], data.y[own], data.trial[own], data.has_eye[own]
            clips = np.unique(clip)
            clip_label = np.array([y[clip == c][0] for c in clips])
            rng = np.random.default_rng([run["seed"], i, h, run["target"], int(v)])
            pred = {"none": [predict(x)]}
            for _ in range(PARTITIONS):
                fold = partition(clip_label, rng)
                out = {k: np.empty(len(y), int) for k in KINDS[1:]}
                for f in range(6):
                    test = np.isin(clip, clips[fold == f])
                    train_clips = clips[fold != f]
                    for k in KINDS[1:]:
                        lab = dict(zip(train_clips, clip_label[fold != f] if k == "shift" else rng.permutation(clip_label[fold != f])))
                        fit = ~test & eye
                        L = levels(x[fit], np.zeros(fit.sum()), clip[fit], np.array([lab[c] for c in clip[fit]]))
                        moved = shift(x[test], L, M)
                        moved[~eye[test], E:] = x[test][~eye[test], E:]
                        out[k][test] = predict(moved)
                for k in KINDS[1:]:
                    pred.setdefault(k, []).append(out[k])
            row = {**run, "val_person": int(v), "val_session": int(h), "epoch": int(epoch)}
            for k, ps in pred.items():
                row[f"f1_{k}"] = np.mean([f1_score(y, p, average="macro", labels=range(4)) for p in ps])
                row[f"clip_{k}"] = np.mean([np.mean([np.bincount(p[clip == c], minlength=4).argmax() == l
                                                     for c, l in zip(clips, clip_label)]) for p in ps])
            rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    chosen = results_of(args.name)
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(check_run, args.name, stem, {k: int(g[k].iloc[0]) for k in ("train_session", "target", "seed")},
                               {int(r.test_session): int(r.epoch) for r in g.itertuples()}) for stem, g in chosen.groupby("stem")]
        table = pd.DataFrame([row for f in futures for row in f.result()])
    out = OUTPUTS_DIR / "analysis_z" / f"level_shift_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_result.csv", index=False)
    person = 100 * table.groupby("val_person")[[f"{m}_{k}" for m in ("f1", "clip") for k in KINDS]].mean()
    person.to_csv(out / "per_person.csv")
    lines = [f"{args.name}: level-shift ceiling on validation persons, n = {len(person)} persons, mean [95% bootstrap]"]
    for m in ("f1", "clip"):
        for k in KINDS:
            lo, hi = interval(person[f"{m}_{k}"])
            lines.append(f"{m:4s} {k:8s} {person[f'{m}_{k}'].mean():6.2f} [{lo:.2f}, {hi:.2f}]")
        for a, b in [("shift", "none"), ("shift", "shuffled"), ("shuffled", "none")]:
            d = person[f"{m}_{a}"] - person[f"{m}_{b}"]
            lo, hi = interval(d)
            lines.append(f"{m:4s} {a} - {b}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}], better for {int((d > 0).sum())}/{len(d)}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
