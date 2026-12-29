"""Check of point 1 (logs/decisions.md, 2026-12-27): does a per-person f learned on session i move the target towards the
group on session j? In z and in the input. Needs a configuration trained with --save weights.

  python -m scripts.check_stability eeg1_mlp_em_lr1e-4 --jobs 4

Writes outputs/analysis_z/stability_<name>/.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from scripts.analyze_z import fusion_z, results_of
from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.dataloader.splits import load_splits
from src.evaluation.stability import fit_ridge, group_window_means, nearest_window, paired, shuffled_clips
from src.evaluation.stats import interval
from src.evaluation.z_analysis import clip_means, distance_to_group
from src.models import build_model
from src.utils.io import OUTPUTS_DIR, load_config

VARIANTS = ["none", "shift", "ridge", "ridge_shuffled", "group_mean"]
_data = None


def ratio(group_x, group_person, group_clip, target_x, target_clip, target):
    """Q1 ratio r of the target on one session, mean over clips."""
    x = np.concatenate([group_x, target_x])
    person = np.concatenate([group_person, np.full(len(target_x), target)])
    clip = np.concatenate([group_clip, target_clip])
    persons = list(np.unique(group_person)) + [target]
    _, _, r = distance_to_group(clip_means(x, person, clip, persons, np.unique(clip)), len(persons) - 1)
    return float(np.nanmean(r))


def one_space(x, person, clip, window, session, target, i, j, rng):
    group = person != target
    out = {}
    g = {t: group & (session == t) for t in (i, j)}
    means = {t: group_window_means(x[g[t]], person[g[t]], clip[g[t]], window[g[t]]) for t in (i, j)}
    ti = (person == target) & (session == i)
    tj = (person == target) & (session == j)
    keep, y = paired(x[ti], clip[ti], window[ti], means[i])
    xi, ci, wi = x[ti][keep], clip[ti][keep], window[ti][keep]
    shift = (xi - y).mean(0)
    ridge = fit_ridge(xi, y, ci)
    mapping = shuffled_clips(ci, rng)
    shuffled = fit_ridge(xi, nearest_window(means[i], np.array([mapping[c] for c in ci]), wi), ci)
    constant = x[g[i]].astype(np.float64).mean(0)

    keep_j, y_j = paired(x[tj], clip[tj], window[tj], means[j])
    shift_j = (x[tj][keep_j] - y_j).mean(0)
    out["cos_shift"] = float(shift @ shift_j / (np.linalg.norm(shift) * np.linalg.norm(shift_j) + 1e-12))
    out["shift_share_i"] = float(np.sum(shift ** 2) / np.mean(np.sum((xi - y) ** 2, 1)))
    out["alpha"] = ridge.alpha
    xj = x[tj].astype(np.float64)
    moved = {"none": xj, "shift": xj - shift, "ridge": ridge.predict(xj), "ridge_shuffled": shuffled.predict(xj),
             "group_mean": np.repeat(constant[None], len(xj), 0)}
    for name, value in moved.items():
        out[f"r_{name}"] = ratio(x[g[j]], person[g[j]], clip[g[j]], value, clip[tj], target)
    return out


def check_run(name, stem, results):
    global _data
    torch.set_num_threads(2)
    if _data is None:
        _data = normalize(load_seed4()), load_splits()
    data, splits = _data
    folder = OUTPUTS_DIR / name
    weights = torch.load(folder / "runs" / stem / "weights.pt")
    model = build_model(load_config(folder / "config.yaml"))
    rows = []
    for r in results:
        i, j, target = r["train_session"], r["test_session"], r["target"]
        persons = list(splits.subjects[target]["train"]) + [target]
        sel = np.flatnonzero(np.isin(data.subject, persons) & np.isin(data.session, [i, j]) & data.has_eye)
        model.load_state_dict(weights[r["epoch"]])
        spaces = {"z": fusion_z(model, data.X_eeg[sel], data.X_eye[sel]),
                  "input": np.concatenate([data.X_eeg[sel], data.X_eye[sel]], 1)}
        rng = np.random.default_rng([r["seed"], i, j, target])
        for space, x in spaces.items():
            rows.append({**r, "space": space, **one_space(x, data.subject[sel], data.trial[sel], data.window[sel],
                                                          data.session[sel], target, i, j, rng)})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    chosen = results_of(args.name)
    columns = ["train_session", "target", "seed", "test_session", "epoch"]
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(check_run, args.name, stem, g[columns].to_dict("records"))
                   for stem, g in chosen.groupby("stem")]
        table = pd.DataFrame([row for f in futures for row in f.result()])
    out = OUTPUTS_DIR / "analysis_z" / f"stability_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_result.csv", index=False)
    lines = [f"{args.name}, arm U, r on session j after a map f learned on session i; one number per target (n = 15)"]
    for space, t in table.groupby("space", sort=False):
        person = t.groupby("target")[[f"r_{v}" for v in VARIANTS] + ["cos_shift", "shift_share_i"]].mean()
        lines.append(f"\n[{space}]  " + "  ".join(f"{v} {person[f'r_{v}'].mean():.3f}" for v in VARIANTS)
                     + f"\n  cosine of mean deviation, session i vs j: {person.cos_shift.mean():.3f};"
                       f" share of the deviation that is a constant shift on session i: {person.shift_share_i.mean():.3f}")
        for a, b in [("ridge", "none"), ("ridge", "ridge_shuffled"), ("shift", "none"), ("ridge", "group_mean")]:
            d = person[f"r_{a}"] - person[f"r_{b}"]
            lo, hi = interval(d)
            lines.append(f"  r({a}) - r({b}): {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], p = {wilcoxon(d).pvalue:.4f},"
                         f" lower for {int((d < 0).sum())}/15")
        person.to_csv(out / f"per_person_{space}.csv")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
