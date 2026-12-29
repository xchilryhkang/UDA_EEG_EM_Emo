"""Network G against A (logs/decisions.md, 2026-12-27): ceiling on group averages, single validation persons, and the
two-stage design (validation person rotated towards the group). Validation session only; test stays closed.

  python -m scripts.check_g eeg1_mlp_em_avg6_lr1e-4 eeg1_mlp_em_lr1e-4 --jobs 4     first = G, second = A

Writes outputs/analysis_z/g_<first>_vs_<second>/.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

from scripts.analyze_z import fusion_z, results_of
from scripts.check_stage2_val import classify
from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.dataloader.splits import load_splits
from src.evaluation.stability import Procrustes, group_window_means, nearest_window, paired, shuffled_clips
from src.evaluation.stats import interval
from src.models import build_model
from src.utils.io import OUTPUTS_DIR, load_config

PERSON_VARIANTS = ["none", "rot_avg_input", "rot_mean_z", "rot_shuffled"]
_data = None


def average_inputs(data, sel):
    """Mean EEG and EM of the selected windows at every (clip, window): arrays and the clip labels."""
    keys = np.stack([data.trial[sel], data.window[sel]], 1)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    out = []
    for X in (data.X_eeg, data.X_eye):
        s = np.zeros((len(uniq), X.shape[1]))
        np.add.at(s, inverse, X[sel].astype(np.float64))
        out.append((s / np.bincount(inverse)[:, None]).astype(np.float32))
    labels = np.zeros(len(uniq), int)
    labels[inverse] = data.y[sel]
    return out[0], out[1], uniq, labels


def check_run(name, stem, run, epoch_for_session):
    global _data
    torch.set_num_threads(2)
    if _data is None:
        _data = normalize(load_seed4()), load_splits()
    data, splits = _data
    folder = OUTPUTS_DIR / name
    weights = torch.load(folder / "runs" / stem / "weights.pt")
    model = build_model(load_config(folder / "config.yaml"))
    i, people = run["train_session"], splits.subjects[run["target"]]
    f1 = lambda y, z: f1_score(y, classify(model, z), average="macro", labels=range(4))
    rows = []
    for h, epoch in epoch_for_session.items():
        model.load_state_dict(weights[epoch])
        group = lambda t: np.flatnonzero(np.isin(data.subject, people["train"]) & (data.session == t) & data.has_eye)
        # (1) ceiling: the 12-person average of session h
        eeg, eye, _, labels = average_inputs(data, group(h))
        ceiling = f1(labels, fusion_z(model, eeg, eye))
        # targets of the rotation on session i
        gi = group(i)
        eeg_i, eye_i, keys_i, _ = average_inputs(data, gi)
        avg_input = {tuple(k): v for k, v in zip(keys_i, fusion_z(model, eeg_i, eye_i))}
        mean_z = group_window_means(fusion_z(model, data.X_eeg[gi], data.X_eye[gi]), data.subject[gi], data.trial[gi],
                                    data.window[gi])
        rng = np.random.default_rng([run["seed"], i, h, run["target"]])
        for v in people["val"]:
            own_i = np.flatnonzero((data.subject == v) & (data.session == i) & data.has_eye)
            zi = fusion_z(model, data.X_eeg[own_i], data.X_eye[own_i])
            ci, wi = data.trial[own_i], data.window[own_i]
            keep, y_avg = paired(zi, ci, wi, avg_input)
            _, y_mean = paired(zi, ci, wi, mean_z)
            xi, ci, wi = zi[keep], ci[keep], wi[keep]
            mapping = shuffled_clips(ci, rng)
            y_shuffled = nearest_window(avg_input, np.array([mapping[c] for c in ci]), wi)
            maps = {"rot_avg_input": Procrustes().fit(xi, y_avg), "rot_mean_z": Procrustes().fit(xi, y_mean),
                    "rot_shuffled": Procrustes().fit(xi, y_shuffled)}
            own_h = np.flatnonzero((data.subject == v) & (data.session == h))
            zh, y = fusion_z(model, data.X_eeg[own_h], data.X_eye[own_h]), data.y[own_h]
            scores = {"none": f1(y, zh), **{k: f1(y, m.predict(zh)) for k, m in maps.items()}}
            rows.append({**run, "val_person": int(v), "val_session": int(h), "epoch": int(epoch), "ceiling": ceiling,
                         **{f"f1_{k}": s for k, s in scores.items()}})
    return rows


def run_config(name, jobs):
    chosen = results_of(name)
    with ProcessPoolExecutor(jobs) as pool:
        futures = []
        for stem, g in chosen.groupby("stem"):
            run = {k: int(g[k].iloc[0]) for k in ("train_session", "target", "seed")}
            futures.append(pool.submit(check_run, name, stem, run,
                                       {int(r.test_session): int(r.epoch) for r in g.itertuples()}))
        return pd.DataFrame([row for f in futures for row in f.result()])


def paired_line(label, d):
    lo, hi = interval(d)
    return f"{label}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}], p = {wilcoxon(d).pvalue:.4f}, better for {int((d > 0).sum())}/{len(d)}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("g")
    ap.add_argument("a")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    out = OUTPUTS_DIR / "analysis_z" / f"g_{args.g}_vs_{args.a}"
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for tag, name in (("G", args.g), ("A", args.a)):
        tables[tag] = run_config(name, args.jobs)
        tables[tag].to_csv(out / f"per_result_{tag}.csv", index=False)
    person = {t: 100 * tables[t].groupby("val_person")[[f"f1_{v}" for v in PERSON_VARIANTS]].mean() for t in tables}
    ceiling = {t: 100 * tables[t].drop_duplicates(["train_session", "target", "seed", "val_session"])
               .groupby("target")["ceiling"].mean() for t in tables}
    lines = [f"G = {args.g}, A = {args.a}; validation session only; macro-F1 (%)",
             f"(1) ceiling, 12-person average input, per target of the run: G {ceiling['G'].mean():.2f}, A {ceiling['A'].mean():.2f}",
             "(2)-(3) validation persons (n = 15): "
             + "; ".join(f"{t}: " + ", ".join(f"{v} {person[t][f'f1_{v}'].mean():.2f}" for v in PERSON_VARIANTS) for t in person),
             "", paired_line("MAIN  G + rotation (avg input) - A, no f", person["G"].f1_rot_avg_input - person["A"].f1_none),
             paired_line("G + rotation (avg input) - A + rotation (avg input)", person["G"].f1_rot_avg_input - person["A"].f1_rot_avg_input),
             paired_line("G, no f - A, no f", person["G"].f1_none - person["A"].f1_none),
             paired_line("G + rotation (avg input) - G, no f", person["G"].f1_rot_avg_input - person["G"].f1_none),
             paired_line("G + rotation (mean z) - A, no f", person["G"].f1_rot_mean_z - person["A"].f1_none),
             paired_line("ceiling G - A (per target, descriptive)", ceiling["G"] - ceiling["A"])]
    pd.concat(person, axis=1).to_csv(out / "per_person.csv")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
