"""Label-free emotion-level shift on validation persons, network A, no training (logs/decisions.md, 2026-12-28).
  python -m scripts.check_level_shift_free eeg1_mlp_em_lr1e-4 --jobs 4   -> outputs/analysis_z/level_shift_free_<name>/
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from scripts.analyze_z import fusion_z, results_of
from scripts.check_level_shift import levels, shift
from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.dataloader.splits import load_splits
from src.evaluation.personal_part import partition
from src.evaluation.stats import interval
from src.models import build_model
from src.utils.io import OUTPUTS_DIR, load_config

KINDS, PARTITIONS = ["none", "hard", "soft", "soft_voice", "voice_true"], 5
_data = None


def clip_means(x, keys):
    """Mean of x per key, keys sorted: (n_keys, F)."""
    return pd.DataFrame(x).groupby(keys).mean().values


def voice(K, target):
    """w by ridge on sum_k w_k K_k ~ target, penalty 0.1 x mean diagonal of the Gram matrix. Returns sum_k w_k K_k."""
    A = K.reshape(len(K), -1)
    G = A @ A.T
    w = np.linalg.solve(G + 0.1 * np.diag(G).mean() * np.eye(len(G)), A @ target.ravel())
    return (w @ A).reshape(target.shape)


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
    # voices: per training person, per-emotion mean over clips of (own clip mean - mean of the other 11)
    g = pd.DataFrame(X[group]).groupby([data.subject[group], data.trial[group]]).mean()
    persons, clips_i = g.index.levels
    xk = g.reindex(pd.MultiIndex.from_product([persons, clips_i])).values.reshape(len(persons), len(clips_i), -1)
    n_other = (~np.isnan(xk)).sum(0) - 1  # a (person, clip) without eye is missing: NaN, left out
    dev = xk - (np.nansum(xk, 0) - xk) / n_other
    lab_i = pd.Series(data.y[group]).groupby(data.trial[group]).first().loc[clips_i].values
    K = np.stack([np.nanmean(dev[:, lab_i == e], 1) for e in range(4)], 1)  # (12, 4, F)

    @torch.no_grad()
    def proba(x):
        model.eval()
        z = fusion_z(model, x[:, :E].astype(np.float32), x[:, E:].astype(np.float32))
        return torch.softmax(model.classifier(torch.from_numpy(z)), 1).numpy()

    def moved(x, eye, L):
        out = shift(x, L, M)
        out[~eye, E:] = x[~eye, E:]
        return out

    rows = []
    for h, epoch in epoch_for_session.items():
        model.load_state_dict(weights[epoch])
        for v in people["val"]:
            own = np.flatnonzero((data.subject == v) & (data.session == h))
            x, y, clip, eye = X[own], data.y[own], data.trial[own], data.has_eye[own]
            clips = np.unique(clip)
            clip_label = np.array([y[clip == c][0] for c in clips])
            xc = clip_means(x[eye], clip[eye])  # clip vectors (24, F), clips with eye only
            have = np.isin(clips, np.unique(clip[eye]))
            p0 = proba(x)
            pc = clip_means(p0[eye], clip[eye])
            hard = pc.argmax(1)
            Lh = np.array([xc[hard == e].mean(0) if (hard == e).any() else np.nan * xc[0] for e in range(4)])
            miss = np.isnan(Lh[:, 0])
            Lh[miss] = M[miss] + (Lh[~miss] - M[~miss]).mean(0)
            Ls = (pc.T @ xc) / pc.sum(0)[:, None]
            preds = {"none": [p0.argmax(1)]}
            for k, L in [("hard", Lh), ("soft", Ls), ("soft_voice", M + voice(K, Ls - M))]:
                preds[k] = [proba(moved(x, eye, L)).argmax(1)]
            rng = np.random.default_rng([run["seed"], i, h, run["target"], int(v)])
            preds["voice_true"] = []
            for _ in range(PARTITIONS):
                fold, out = partition(clip_label, rng), np.empty(len(y), int)
                for f in range(6):
                    test, fit = np.isin(clip, clips[fold == f]), ~np.isin(clip, clips[fold == f]) & eye
                    L = levels(x[fit], np.zeros(fit.sum()), clip[fit], y[fit])
                    out[test] = proba(moved(x[test], eye[test], M + voice(K, L - M))).argmax(1)
                preds["voice_true"].append(out)
            row = {**run, "val_person": int(v), "val_session": int(h), "epoch": int(epoch), "hard_missing": int(miss.sum()),
                   "clips_without_eye": int((~have).sum())}
            for k, ps in preds.items():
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
    out = OUTPUTS_DIR / "analysis_z" / f"level_shift_free_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_result.csv", index=False)
    person = 100 * table.groupby("val_person")[[f"{m}_{k}" for m in ("f1", "clip") for k in KINDS]].mean()
    person.to_csv(out / "per_person.csv")
    lines = [f"{args.name}: label-free level shift, n = {len(person)} validation persons, mean [95% bootstrap];"
             f" results with an emotion missing under hard labels: {int((table.hard_missing > 0).sum())}/{len(table)}"]
    for m in ("f1", "clip"):
        for k in KINDS:
            lo, hi = interval(person[f"{m}_{k}"])
            d = person[f"{m}_{k}"] - person[f"{m}_none"]
            dlo, dhi = interval(d)
            lines.append(f"{m:4s} {k:10s} {person[f'{m}_{k}'].mean():6.2f} [{lo:.2f}, {hi:.2f}]"
                         + ("" if k == "none" else f"   vs none {d.mean():+.2f} [{dlo:+.2f}, {dhi:+.2f}], better for {int((d > 0).sum())}/{len(d)}"))
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
