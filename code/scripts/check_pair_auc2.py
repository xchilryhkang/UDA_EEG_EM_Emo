"""Pair similarity of clips, EEG and eye cosine averaged: within vs between persons, without neutral, per emotion, and
by whether A gets the clip right (logs/decisions.md, 2026-12-28).
  python -m scripts.check_pair_auc2 --jobs 4   -> outputs/analysis_z/pair_auc2/
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from scripts.analyze_z import results_of
from scripts.check_cross_shift import proba
from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.dataloader.splits import load_splits
from src.evaluation.personal_part import clip_vectors
from src.evaluation.stats import interval
from src.models import build_model
from src.utils.io import OUTPUTS_DIR, load_config

NAME = "eeg1_mlp_em_lr1e-4"
_data = None


def units(x, ok):
    """Centre over the person-session's clips with ok, unit length; NaN where not ok. x (P, D, C, F)."""
    w = ok[..., None]
    u = x - (x * w).sum(2, keepdims=True) / w.sum(2, keepdims=True)
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    return np.where(w, u, np.nan)


def auc(same, sim):
    keep = ~np.isnan(sim)
    return roc_auc_score(same[keep], sim[keep])


def a_labels(stem, run, epoch_for_session):
    """A's clip labels for the validation persons on day h: list of (person, h, labels (C,))."""
    global _data
    torch.set_num_threads(1)
    if _data is None:
        d = normalize(load_seed4())
        _data = d, load_splits(), np.concatenate([d.X_eeg, d.X_eye], 1)
    data, splits, X = _data
    folder = OUTPUTS_DIR / NAME
    weights, model = torch.load(folder / "runs" / stem / "weights.pt"), build_model(load_config(folder / "config.yaml"))
    out = []
    for h, epoch in epoch_for_session.items():
        model.load_state_dict(weights[epoch])
        for v in splits.subjects[run["target"]]["val"]:
            own = (data.subject == v) & (data.session == h)
            p = pd.DataFrame(proba(model, X[own], data.X_eeg.shape[1])).groupby(data.trial[own]).mean()
            out.append((int(v), int(h), p.values.argmax(1)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    eeg, eye, ok, labels, persons, sessions, _ = clip_vectors(normalize(load_seed4()))
    ue, um = units(eeg, ok), units(eye, ok)
    P, D, C = ok.shape
    # sim[d] (P, C, P, C): mean of the two cosines; NaN on the same clip of the same person
    sim = 0.5 * (np.einsum("pdcf,qdkf->dpcqk", ue, ue) + np.einsum("pdcf,qdkf->dpcqk", um, um))
    same = labels[:, :, None] == labels[:, None, :]  # (D, C, C)
    other_clip = ~np.eye(C, dtype=bool)
    rows = []
    for p in range(P):
        for d in range(D):
            r = {"person": int(persons[p]), "session": int(sessions[d])}
            s, y = sim[d, p, :, p], same[d]
            iu = np.triu_indices(C, 1)
            r["within"] = auc(y[iu], s[iu])
            q = [k for k in range(P) if k != p]
            r["between"] = auc(np.broadcast_to(y[other_clip], (len(q), other_clip.sum())).ravel(),
                               sim[d, p][:, q].transpose(1, 0, 2)[:, other_clip].ravel())
            emo = labels[d] != 0
            m = emo[iu[0]] & emo[iu[1]]
            r["within, no neutral"] = auc(y[iu][m], s[iu][m])
            for e in range(4):
                m = (labels[d][iu[0]] == e) | (labels[d][iu[1]] == e)
                r[f"emotion {e}"] = auc(y[iu][m], s[iu][m])
            rows.append(r)
    t = pd.DataFrame(rows)
    chosen = results_of(NAME)
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(a_labels, stem, {k: int(g[k].iloc[0]) for k in ("train_session", "target", "seed")},
                               {int(r.test_session): int(r.epoch) for r in g.itertuples()}) for stem, g in chosen.groupby("stem")]
        preds = [x for f in futures for x in f.result()]
    q4 = []
    for v, h, pred in preds:
        p, d = int(np.flatnonzero(persons == v)[0]), int(np.flatnonzero(sessions == h)[0])
        for c in range(C):
            s = sim[d, p, c, p]
            m = other_clip[c] & ~np.isnan(s)
            if np.isnan(s).all():
                continue
            q4.append({"person": v, "right": pred[c] == labels[d, c], "auc": roc_auc_score(same[d, c][m], s[m])})
    q4 = pd.DataFrame(q4).groupby(["person", "right"]).auc.mean().unstack()
    person = 100 * t.groupby("person").mean().drop(columns="session")
    person["within - between"] = person.within - person.between
    person["clip A right"], person["clip A wrong"] = 100 * q4[True], 100 * q4[False]
    person["right - wrong"] = person["clip A right"] - person["clip A wrong"]
    out = OUTPUTS_DIR / "analysis_z" / "pair_auc2"
    out.mkdir(parents=True, exist_ok=True)
    person.to_csv(out / "per_person.csv")
    lines = ["pair AUC (%), similarity = mean of EEG and eye cosine on raw centred clip vectors, 50 = chance;"
             " mean [95% bootstrap over 15 persons], persons above 0 (differences) or 50"]
    for c in person.columns:
        x = person[c].dropna()
        lo, hi = interval(x)
        ref = 0 if "-" in c else 50
        lines.append(f"{c:20s} {x.mean():7.2f} [{lo:.2f}, {hi:.2f}]  {int((x > ref).sum())}/{len(x)}")
    lines.append("emotion 0 neutral, 1 sad, 2 fear, 3 happy; Q4 rows: 2 validation persons, day j, network A, 3 seeds")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
