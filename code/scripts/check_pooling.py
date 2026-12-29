"""Label-free pooling of a person's clips with a pair comparator, network A, validation persons, day j
(logs/decisions.md, 2026-12-28).   python -m scripts.check_pooling --jobs 4   -> outputs/analysis_z/pooling/
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from scripts.analyze_z import results_of
from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.dataloader.splits import load_splits
from src.evaluation.stats import interval
from src.models import build_model
from src.utils.io import OUTPUTS_DIR, load_config

NAME, BETAS, MAIN = "eeg1_mlp_em_lr1e-4", (0.3, 0.6, 1.0), 0.6
PRIOR = np.log(60 / 216)
_data = None


def cosines(v):
    """v (C, F), NaN rows allowed: cosine matrix after centring over the clips; NaN for a missing clip."""
    ok = ~np.isnan(v[:, 0])
    u = v - v[ok].mean(0)
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    return u @ u.T


def clip_mean(x, clip, keep, clips):
    return pd.DataFrame(x[keep]).groupby(clip[keep]).mean().reindex(clips).values


def pool(p, S, beta, rounds=30):
    q = p.copy()
    for _ in range(rounds):
        new = p * np.exp(beta * (S @ q))
        q = 0.5 * q + 0.5 * new / new.sum(1, keepdims=True)
    return q


def check_run(stem, run, epoch_for_session):
    global _data
    torch.set_num_threads(1)
    if _data is None:
        _data = normalize(load_seed4()), load_splits()
    data, splits = _data
    folder = OUTPUTS_DIR / NAME
    weights, model = torch.load(folder / "runs" / stem / "weights.pt"), build_model(load_config(folder / "config.yaml"))
    model.eval()
    i, people = run["train_session"], splits.subjects[run["target"]]

    @torch.no_grad()
    def views(person, day):
        """Clip vectors {x: (eeg, eye), z: (eeg branch, eye branch)}, clip labels, clip mean softmax, window index."""
        own = np.flatnonzero((data.subject == person) & (data.session == day))
        clip, eye = data.trial[own], data.has_eye[own]
        clips = np.unique(clip)
        e, m = torch.from_numpy(data.X_eeg[own]), torch.from_numpy(data.X_eye[own])
        ze, zm = model.eeg(e), model.em(m)
        prob = model.classifier(model.fusion(ze, zm)).softmax(1).numpy()
        allw = np.ones(len(own), bool)
        v = {"x": (clip_mean(data.X_eeg[own], clip, allw, clips), clip_mean(data.X_eye[own], clip, eye, clips)),
             "z": (clip_mean(ze.numpy(), clip, allw, clips), clip_mean(zm.numpy(), clip, eye, clips))}
        lab = np.array([data.y[own][clip == c][0] for c in clips])
        return {k: [cosines(a) for a in pair] for k, pair in v.items()}, lab, clip_mean(prob, clip, allw, clips), clip, clips, data.y[own], prob

    def comparator(train_views, kind):
        iu = np.triu_indices(24, 1)
        feats, same = [], []
        for cos, lab in train_views:
            f = np.stack([c[iu] for c in cos[kind]], 1)
            keep = ~np.isnan(f).any(1)
            feats.append(f[keep]); same.append((lab[iu[0]] == lab[iu[1]])[keep])
        return LogisticRegression().fit(np.concatenate(feats), np.concatenate(same))

    def S_of(cmp, cos):
        f = np.stack([c.ravel() for c in cos], 1)
        s = np.zeros(len(f))
        keep = ~np.isnan(f).any(1)
        s[keep] = cmp.decision_function(f[keep]) - PRIOR
        S = s.reshape(cos[0].shape)
        np.fill_diagonal(S, 0)
        return S

    rows = []
    for h, epoch in epoch_for_session.items():
        model.load_state_dict(weights[epoch])
        train_views = [views(k, i)[:2] for k in people["train"]]
        cmp = {k: comparator(train_views, k) for k in ("x", "z")}
        for v in people["val"]:
            cos, lab, p, clip, clips, y, prob = views(v, h)
            rng = np.random.default_rng([run["seed"], i, h, run["target"], int(v)])
            perm = rng.permutation(len(clips))
            S = {"x": S_of(cmp["x"], cos["x"]), "z": S_of(cmp["z"], cos["z"])}
            S["shuffled"] = S["x"][perm][:, perm]
            to_window = lambda c_lab: c_lab[np.searchsorted(clips, clip)]
            labels = {"a_window": prob.argmax(1), "b_clip": to_window(p.argmax(1))}
            for beta in BETAS:
                for k, name in (("x", "c_pool_x"), ("z", "d_pool_z"), ("shuffled", "e_shuffled")):
                    labels[f"{name}_{beta}"] = to_window(pool(p, S[k], beta).argmax(1))
            row = {**run, "val_person": int(v), "val_session": int(h)}
            for k, w in labels.items():
                row[f"f1_{k}"] = f1_score(y, w, average="macro", labels=range(4))
                row[f"clip_{k}"] = np.mean([np.bincount(w[clip == c], minlength=4).argmax() == l for c, l in zip(clips, lab)])
                for e, f in enumerate(f1_score(y, w, average=None, labels=range(4))):
                    row[f"emo{e}_{k}"] = f
            rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    chosen = results_of(NAME)
    with ProcessPoolExecutor(args.jobs) as pool_:
        futures = [pool_.submit(check_run, stem, {k: int(g[k].iloc[0]) for k in ("train_session", "target", "seed")},
                                {int(r.test_session): int(r.epoch) for r in g.itertuples()}) for stem, g in chosen.groupby("stem")]
        table = pd.DataFrame([row for f in futures for row in f.result()])
    out = OUTPUTS_DIR / "analysis_z" / "pooling"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_result.csv", index=False)
    person = 100 * table.drop(columns=["train_session", "target", "seed", "val_session"]).groupby("val_person").mean()
    person.to_csv(out / "per_person.csv")
    ci = lambda s: "{:6.2f} [{:6.2f}, {:6.2f}]".format(s.mean(), *interval(s))
    variants = ["a_window", "b_clip"] + [f"{n}_{b}" for b in BETAS for n in ("c_pool_x", "d_pool_z", "e_shuffled")]
    lines = [f"pooling within a person, {len(person)} validation persons, mean [95% bootstrap]; beta {MAIN} is the main value",
             f"{'variant':18s} {'macro-F1':>24s} {'clip acc':>24s}   F1 neutral / sad / fear / happy"]
    for k in variants:
        lines.append(f"{k:18s} {ci(person[f'f1_{k}'])} {ci(person[f'clip_{k}'])}   "
                     + " / ".join(f"{person[f'emo{e}_{k}'].mean():.1f}" for e in range(4)))
    for k in [f"{n}_{b}" for b in BETAS for n in ("c_pool_x", "d_pool_z", "e_shuffled")]:
        for m in ("f1", "clip"):
            d = person[f"{m}_{k}"] - person[f"{m}_b_clip"]
            lines.append(f"{k} - b_clip, {m:4s}: {ci(d)}, better for {int((d > 0).sum())}/{len(d)}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
