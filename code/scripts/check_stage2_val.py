"""Stage-2 test on validation persons (logs/decisions.md, 2026-12-27). Validation scores only; test stays closed.

  python -m scripts.check_stage2_val eeg1_mlp_em_lr1e-4 --jobs 4

Writes outputs/analysis_z/stage2_val_<name>/.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

from scripts.analyze_z import fusion_z, results_of
from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.dataloader.splits import load_splits
from src.evaluation.stability import Coral, Procrustes, fit_ridge, group_window_means, nearest_window, paired, shuffled_clips
from src.evaluation.stats import interval
from src.models import build_model
from src.utils.io import OUTPUTS_DIR, load_config

VARIANTS = ["none", "ridge", "ridge_shuffled", "coral", "rotation", "rotation_shuffled"]
_data = None


@torch.no_grad()
def classify(model, z):
    model.eval()
    return model.classifier(torch.from_numpy(np.asarray(z, np.float32))).argmax(1).numpy()


def check_run(name, stem, run, epoch_for_session):
    """run: train_session, target, seed. epoch_for_session: validation session h -> epoch chosen on the other one."""
    global _data
    torch.set_num_threads(2)
    if _data is None:
        _data = normalize(load_seed4()), load_splits()
    data, splits = _data
    folder = OUTPUTS_DIR / name
    weights = torch.load(folder / "runs" / stem / "weights.pt")
    model = build_model(load_config(folder / "config.yaml"))
    i = run["train_session"]
    people = splits.subjects[run["target"]]
    rows = []
    for h, epoch in epoch_for_session.items():
        model.load_state_dict(weights[epoch])
        z_of = lambda sel: fusion_z(model, data.X_eeg[sel], data.X_eye[sel])
        group = np.flatnonzero(np.isin(data.subject, people["train"]) & (data.session == i) & data.has_eye)
        zg = z_of(group)
        means = group_window_means(zg, data.subject[group], data.trial[group], data.window[group])
        rng = np.random.default_rng([run["seed"], i, h, run["target"]])
        for v in people["val"]:
            own_i = np.flatnonzero((data.subject == v) & (data.session == i) & data.has_eye)
            zi = z_of(own_i)
            keep, y = paired(zi, data.trial[own_i], data.window[own_i], means)
            xi, ci, wi = zi[keep], data.trial[own_i][keep], data.window[own_i][keep]
            mapping = shuffled_clips(ci, rng)
            y_shuffled = nearest_window(means, np.array([mapping[c] for c in ci]), wi)
            maps = {"ridge": fit_ridge(xi, y, ci), "ridge_shuffled": fit_ridge(xi, y_shuffled, ci),
                    "coral": Coral().fit(zi, zg), "rotation": Procrustes().fit(xi, y),
                    "rotation_shuffled": Procrustes().fit(xi, y_shuffled)}
            own_h = np.flatnonzero((data.subject == v) & (data.session == h))  # every window, as in the protocol
            zh, labels = z_of(own_h), data.y[own_h]
            moved = {"none": zh, **{k: m.predict(zh) for k, m in maps.items()}}
            rows.append({**run, "val_person": int(v), "val_session": int(h), "epoch": int(epoch),
                         **{f"f1_{k}": f1_score(labels, classify(model, z), average="macro", labels=range(4))
                            for k, z in moved.items()}})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tag", default="", help="suffix of the output folder")
    args = ap.parse_args()
    chosen = results_of(args.name)  # arm U only
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = []
        for stem, g in chosen.groupby("stem"):
            run = {k: int(g[k].iloc[0]) for k in ("train_session", "target", "seed")}
            # the U result tested on h chose its epoch on the other validation session
            epoch_for_session = {int(r.test_session): int(r.epoch) for r in g.itertuples()}
            futures.append(pool.submit(check_run, args.name, stem, run, epoch_for_session))
        table = pd.DataFrame([row for f in futures for row in f.result()])
    out = OUTPUTS_DIR / "analysis_z" / f"stage2_val_{args.name}{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_result.csv", index=False)
    person = 100 * table.groupby("val_person")[[f"f1_{v}" for v in VARIANTS]].mean()
    person.to_csv(out / "per_person.csv")
    lines = [f"{args.name}: validation macro-F1 (%) of validation persons after a stage-2 map f, n = {len(person)} persons",
             "  ".join(f"{v} {person[f'f1_{v}'].mean():.2f}" for v in VARIANTS)]
    for a, b in [("ridge", "none"), ("ridge", "ridge_shuffled"), ("coral", "none"), ("ridge", "coral"),
                 ("rotation", "none"), ("rotation", "rotation_shuffled"), ("rotation", "ridge")]:
        d = person[f"f1_{a}"] - person[f"f1_{b}"]
        lo, hi = interval(d)
        lines.append(f"{a} - {b}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}], p = {wilcoxon(d).pvalue:.4f},"
                     f" better for {int((d > 0).sum())}/{len(d)}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
