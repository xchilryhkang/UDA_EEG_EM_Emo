"""Cross-labelled level shift on validation persons, seed 0, no training (logs/decisions.md, 2026-12-28): EEG and eye
shifted separately, levels of one modality estimated with the soft labels of the other modality's own network.
  python -m scripts.check_cross_shift --jobs 4   -> outputs/analysis_z/cross_shift/
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from scripts.analyze_z import results_of
from scripts.check_level_shift import levels, shift
from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.dataloader.splits import load_splits
from src.evaluation.personal_part import partition
from src.evaluation.stats import interval
from src.models import build_model
from src.utils.io import OUTPUTS_DIR, load_config

NETS = {"A": "eeg1_mlp_em_lr1e-4", "E": "eeg1_only_lr1e-4", "M": "em_only_lr1e-4"}
KINDS, PARTITIONS = ["none", "cross", "self", "ceiling"], 5
_data = None


def load(name, stem):
    folder = OUTPUTS_DIR / name
    model = build_model(load_config(folder / "config.yaml"))
    return model, torch.load(folder / "runs" / stem / "weights.pt")


@torch.no_grad()
def proba(model, x, E):
    model.eval()
    b = {"X_eeg": torch.from_numpy(x[:, :E].astype(np.float32)), "X_eye": torch.from_numpy(x[:, E:].astype(np.float32))}
    return model(b).softmax(1).numpy()


def check_run(stem, run, epochs):
    """epochs: {net: {validation session h: epoch}}."""
    global _data
    torch.set_num_threads(1)
    if _data is None:
        d = normalize(load_seed4())
        _data = d, load_splits(), np.concatenate([d.X_eeg, d.X_eye], 1).astype(np.float64)
    data, splits, X = _data
    nets = {k: load(n, stem) for k, n in NETS.items()}
    i, people, E = run["train_session"], splits.subjects[run["target"]], data.X_eeg.shape[1]
    group = np.isin(data.subject, people["train"]) & (data.session == i) & data.has_eye
    M = levels(X[group], data.subject[group], data.trial[group], data.y[group])
    parts = [slice(0, E), slice(E, None)]

    def moved(x, eye, L_eeg, L_eye):
        out = np.concatenate([shift(x[:, s], L[:, s], M[:, s]) for s, L in zip(parts, (L_eeg, L_eye))], 1)
        out[~eye, E:] = x[~eye, E:]
        return out

    rows = []
    for h in epochs["A"]:
        for k, (model, w) in nets.items():
            model.load_state_dict(w[epochs[k][h]])
        for v in people["val"]:
            own = np.flatnonzero((data.subject == v) & (data.session == h))
            x, y, clip, eye = X[own], data.y[own], data.trial[own], data.has_eye[own]
            clips = np.unique(clip)
            clip_label = np.array([y[clip == c][0] for c in clips])
            xc = pd.DataFrame(x[eye]).groupby(clip[eye]).mean()
            p = {k: proba(nets[k][0], x, E) for k in NETS}
            soft = {k: pd.DataFrame(p[k][eye]).groupby(clip[eye]).mean().values for k in ("E", "M")}
            L = {k: (s.T @ xc.values) / s.sum(0)[:, None] for k, s in soft.items()}
            A = nets["A"][0]
            preds = {"none": [p["A"].argmax(1)],
                     "cross": [proba(A, moved(x, eye, L["M"], L["E"]), E).argmax(1)],
                     "self": [proba(A, moved(x, eye, L["E"], L["M"]), E).argmax(1)], "ceiling": []}
            rng = np.random.default_rng([0, i, h, run["target"], int(v)])
            for _ in range(PARTITIONS):
                fold, out = partition(clip_label, rng), np.empty(len(y), int)
                for f in range(6):
                    test = np.isin(clip, clips[fold == f])
                    fit = ~test & eye
                    Lt = levels(x[fit], np.zeros(fit.sum()), clip[fit], y[fit])
                    out[test] = proba(A, moved(x[test], eye[test], Lt, Lt), E).argmax(1)
                preds["ceiling"].append(out)
            vote = lambda q: np.array([np.bincount(q[clip == c], minlength=4).argmax() for c in clips])
            row = {**run, "val_person": int(v), "val_session": int(h)}
            for k, ps in preds.items():
                row[f"f1_{k}"] = np.mean([f1_score(y, q, average="macro", labels=range(4)) for q in ps])
                row[f"clip_{k}"] = np.mean([(vote(q) == clip_label).mean() for q in ps])
            wrong = {k: vote(p[k].argmax(1)) != clip_label for k in ("E", "M")}
            row.update(clip_E=wrong["E"].__invert__().mean(), clip_M=wrong["M"].__invert__().mean(),
                       both_wrong=(wrong["E"] & wrong["M"]).mean(),
                       phi=np.corrcoef(wrong["E"], wrong["M"])[0, 1] if wrong["E"].std() * wrong["M"].std() > 0 else np.nan)
            rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    chosen = {k: results_of(n).query("seed == 0") for k, n in NETS.items()}
    jobs = []
    for stem, g in chosen["A"].groupby("stem"):
        epochs = {k: {int(r.test_session): int(r.epoch) for r in c[c.stem == stem].itertuples()} for k, c in chosen.items()}
        jobs.append((stem, {k: int(g[k].iloc[0]) for k in ("train_session", "target", "seed")}, epochs))
    with ProcessPoolExecutor(args.jobs) as pool:
        table = pd.DataFrame([row for rows in pool.map(check_run, *zip(*jobs)) for row in rows])
    out = OUTPUTS_DIR / "analysis_z" / "cross_shift"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_result.csv", index=False)
    cols = [f"{m}_{k}" for m in ("f1", "clip") for k in KINDS] + ["clip_E", "clip_M", "both_wrong", "phi"]
    person = table.groupby("val_person")[cols].mean()
    person[cols[:-1]] *= 100
    person.to_csv(out / "per_person.csv")
    ci = lambda s: "{:.2f} [{:.2f}, {:.2f}]".format(s.mean(), *interval(s))
    lines = [f"cross-labelled level shift, seed 0, n = {len(person)} validation persons, mean [95% bootstrap]"]
    for m in ("f1", "clip"):
        for k in KINDS:
            lines.append(f"{m:4s} {k:8s} {ci(person[f'{m}_{k}'])}")
        for a, b in [("cross", "none"), ("self", "none"), ("ceiling", "none"), ("cross", "self")]:
            d = person[f"{m}_{a}"] - person[f"{m}_{b}"]
            lines.append(f"{m:4s} {a} - {b}: {ci(d)}, better for {int((d > 0).sum())}/{len(d)}")
    lines += [f"clip accuracy EEG-only {ci(person.clip_E)}, eye-only {ci(person.clip_M)}",
              f"clips wrong in both {ci(person.both_wrong)}; error correlation phi {ci(person.phi.dropna())}"]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
