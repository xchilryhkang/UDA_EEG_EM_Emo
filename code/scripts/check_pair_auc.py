"""Are two clips of the same emotion more alike, for one person, than two of different emotions? (logs/decisions.md, 2026-12-28)
  python -m scripts.check_pair_auc --jobs 4   -> outputs/analysis_z/pair_auc/
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from scripts.analyze_z import fusion_z, results_of
from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.dataloader.splits import load_splits
from src.evaluation.personal_part import clip_vectors, group_means
from src.evaluation.stats import interval
from src.models import build_model
from src.utils.io import OUTPUTS_DIR, load_config

NAME = "eeg1_mlp_em_lr1e-4"
_data = None


def pair_auc(v, labels, ok=None):
    """v (C, F) clip vectors, labels (C,): AUC of cosine similarity (centred over clips) for same vs different emotion."""
    keep = np.ones(len(v), bool) if ok is None else ok
    v, labels = v[keep] - v[keep].mean(0), labels[keep]
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    a, b = np.triu_indices(len(v), 1)
    return roc_auc_score(labels[a] == labels[b], (v[a] * v[b]).sum(1))


def order_auc(labels):
    a, b = np.triu_indices(len(labels), 1)
    return roc_auc_score(labels[a] == labels[b], -np.abs(a - b))


def z_run(stem, run, epoch_for_session):
    global _data
    torch.set_num_threads(1)
    if _data is None:
        _data = normalize(load_seed4()), load_splits()
    data, splits = _data
    folder = OUTPUTS_DIR / NAME
    weights, model = torch.load(folder / "runs" / stem / "weights.pt"), build_model(load_config(folder / "config.yaml"))
    rows = []
    for h, epoch in epoch_for_session.items():
        model.load_state_dict(weights[epoch])
        for v in splits.subjects[run["target"]]["val"]:
            own = np.flatnonzero((data.subject == v) & (data.session == h) & data.has_eye)
            z = pd.DataFrame(fusion_z(model, data.X_eeg[own], data.X_eye[own])).groupby(data.trial[own]).mean()
            lab = pd.Series(data.y[own]).groupby(data.trial[own]).first().loc[z.index].values
            rows.append({"person": int(v), "auc": pair_auc(z.values, lab)})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    eeg, eye, ok, labels, persons, *_ = clip_vectors(normalize(load_seed4()))
    full = np.ones_like(ok)
    sets = {"EEG": (eeg, full), "eye": (eye, ok), "EEG + eye": (np.concatenate([eeg, eye], -1), ok)}
    rows = []
    for name, (x, o) in sets.items():
        g = group_means(x, o)
        for p in range(len(persons)):
            for d in range(labels.shape[0]):
                rows += [{"input": f"raw {name}", "person": int(persons[p]), "auc": pair_auc(x[p, d], labels[d], o[p, d])},
                         {"input": f"group mean {name}", "person": int(persons[p]), "auc": pair_auc(g[p, d], labels[d])}]
    rows += [{"input": "clip order (control)", "person": int(p), "auc": order_auc(labels[d])} for p in persons for d in range(3)]
    chosen = results_of(NAME)
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(z_run, stem, {k: int(g[k].iloc[0]) for k in ("train_session", "target", "seed")},
                               {int(r.test_session): int(r.epoch) for r in g.itertuples()}) for stem, g in chosen.groupby("stem")]
        rows += [{"input": "z of A (val persons, day j)", **r} for f in futures for r in f.result()]
    person = 100 * pd.DataFrame(rows).groupby(["input", "person"]).auc.mean().unstack(0)
    out = OUTPUTS_DIR / "analysis_z" / "pair_auc"
    out.mkdir(parents=True, exist_ok=True)
    person.to_csv(out / "per_person.csv")
    lines = ["pair AUC (%), same vs different emotion among the 24 clips of one person-session, 50 = chance;"
             " mean [95% bootstrap over 15 persons], persons above 50"]
    for c in person.columns:
        lines.append(f"{c:30s} {person[c].mean():6.2f} [{interval(person[c])[0]:.2f}, {interval(person[c])[1]:.2f}]"
                     f"  {int((person[c] > 50).sum())}/{len(person)}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
