"""Fit halves (logs/decisions.md, 2026-12-28): is a window that resembles the 12-person mean easier for network A, and
how does a split by the network's confidence compare? Validation persons on session j only; test stays closed.

  python -m scripts.check_fit_halves eeg1_mlp_em_lr1e-4 --jobs 4

Writes outputs/analysis_z/fit_halves_<name>/.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import f1_score

from scripts.analyze_z import results_of
from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.dataloader.splits import load_splits
from src.evaluation.stability import group_window_means, paired
from src.evaluation.stats import interval
from src.models import build_model
from src.utils.io import OUTPUTS_DIR, load_config

SPLITS_BY = ["fit_eeg", "fit_eye", "confidence", "dist_eeg", "dist_eye"]  # dist: lower = closer, so it is negated
_data = None


def pearson_rows(a, b):
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def halves(score, groups):
    """True for the upper half of score within each group (median split; ties go to the lower half)."""
    high = np.zeros(len(score), bool)
    for g in np.unique(groups):
        own = np.flatnonzero(groups == g)
        order = own[np.argsort(score[own], kind="stable")]
        high[order[len(order) // 2:]] = True
    return high


@torch.no_grad()
def probabilities(model, X_eeg, X_eye):
    model.eval()
    batch = {"X_eeg": torch.from_numpy(X_eeg), "X_eye": torch.from_numpy(X_eye)}
    return model(batch).softmax(1).numpy()


def check_run(name, stem, results):
    global _data
    torch.set_num_threads(2)
    if _data is None:
        _data = normalize(load_seed4()), load_splits()
    data, splits = _data
    folder = OUTPUTS_DIR / name
    weights = torch.load(folder / "runs" / stem / "weights.pt")
    model = build_model(load_config(folder / "config.yaml"))
    f1 = lambda y, p: f1_score(y, p, average="macro", labels=range(4))
    rows, windows = [], []
    for r in results:
        j, people = r["test_session"], splits.subjects[r["target"]]
        model.load_state_dict(weights[r["epoch"]])
        g = np.flatnonzero(np.isin(data.subject, people["train"]) & (data.session == j) & data.has_eye)
        means = {m: group_window_means(X[g], data.subject[g], data.trial[g], data.window[g])
                 for m, X in (("eeg", data.X_eeg), ("eye", data.X_eye))}
        for v in people["val"]:
            own = np.flatnonzero((data.subject == v) & (data.session == j) & data.has_eye)
            clip, window, y = data.trial[own], data.window[own], data.y[own]
            score = {}
            for m, X in (("eeg", data.X_eeg), ("eye", data.X_eye)):
                keep, mean = paired(X[own], clip, window, means[m])
                assert keep.all()
                score[f"fit_{m}"] = pearson_rows(X[own].astype(np.float64), mean)
                score[f"dist_{m}"] = -np.linalg.norm(X[own] - mean, axis=1)
            p = probabilities(model, data.X_eeg[own], data.X_eye[own])
            pred, score["confidence"] = p.argmax(1), p.max(1)
            row = {**r, "val_person": int(v), "n": len(own), "f1_all": f1(y, pred)}
            for by in SPLITS_BY:
                for within, groups in (("run", np.zeros(len(own))), ("clip", clip)):
                    high = halves(score[by], groups)
                    row[f"{by}_{within}_high"] = f1(y[high], pred[high])
                    row[f"{by}_{within}_low"] = f1(y[~high], pred[~high])
            for a, b in (("fit_eeg", "confidence"), ("fit_eye", "confidence"), ("fit_eeg", "fit_eye")):
                row[f"rho_{a}_{b}"] = spearmanr(score[a], score[b]).statistic
                row[f"overlap_{a}_{b}"] = (halves(score[a], np.zeros(len(own))) == halves(score[b], np.zeros(len(own)))).mean()
            rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    chosen = results_of(args.name)
    columns = ["train_session", "target", "seed", "test_session", "epoch"]
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(check_run, args.name, stem, g[columns].to_dict("records")) for stem, g in chosen.groupby("stem")]
        table = pd.DataFrame([row for f in futures for row in f.result()])
    out = OUTPUTS_DIR / "analysis_z" / f"fit_halves_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_result.csv", index=False)
    person = table.groupby("val_person").mean(numeric_only=True)
    lines = [f"{args.name}: validation persons on session j, macro-F1 (%) of each half, n = {len(person)} persons",
             f"all windows: {100 * person.f1_all.mean():.2f}"]
    for within in ("run", "clip"):
        lines.append(f"\nsplit within each {'(person, result)' if within == 'run' else 'clip'}")
        for by in SPLITS_BY:
            hi, lo = 100 * person[f"{by}_{within}_high"], 100 * person[f"{by}_{within}_low"]
            d = hi - lo
            a, b = interval(d)
            lines.append(f"  {by:10s} high {hi.mean():6.2f}  low {lo.mean():6.2f}  high - low {d.mean():+6.2f} [{a:+.2f}, {b:+.2f}],"
                         f" p = {wilcoxon(d).pvalue:.4f}, higher for {int((d > 0).sum())}/15")
    lines.append("\nrelations (mean over persons): " + ", ".join(
        f"{c} {person[c].mean():.3f}" for c in person.columns if c.startswith(("rho_", "overlap_"))))
    person.to_csv(out / "per_person.csv")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
