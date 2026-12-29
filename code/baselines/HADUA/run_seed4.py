"""HADUA on SEED-IV, cross-day protocol (DEVIATIONS.md). One command runs everything, resumes, and writes the summary.

  python run_seed4.py                          # all runs, then summary
  python run_seed4.py --data /kaggle/input/x  # folder with seed4_features.npz and seed4_meta.csv
  python run_seed4.py --summary               # summary of the finished runs only

Run: source = the 14 other persons on day i (labelled), target = person k on day j (unlabelled, all its windows,
transductive as in the paper), fixed 200 epochs, final epoch scored, no validation. Arm U: j != i (main result).
Arm S: j = i, the target watched the same clips as the source: S - U measures how much the score rests on clip
identity. Shortcut outputs per run: clip retrieval from source clip prototypes (fused features and raw input).
--no-align: the MMD and CMMD losses are 0, all else equal (the target still passes through the network, so BatchNorm
sees it, and the random draws are the same). On Kaggle: kaggle_align.py and kaggle_noalign.py.
"""
import argparse
import json
import os
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import SDA_DDA_3  # noqa: E402
import seed4_data  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_CLASS, EEG_DIM = 4, 310
# the paper's reference configuration (README): Adam, batch 128, 200 epochs, lr 5e-3 backbone / 5e-2 attention
DEFAULTS = dict(epochs=200, batch=128, lr=0.05, weight_decay=1e-3, heads=16, hidden=128, classifier_lr=0.0)
# classifier_lr: multiple of lr for the classifier. 0 = not trained, as published (DEVIATIONS.md): with x1 (5e-2) the
# source loss stays at ln 4 and every target window gets one class; x0.1 also trains


def setup_seed(seed):
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed), torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True


def rows(d, persons, session):
    return np.flatnonzero(np.isin(d["subject"], persons) & (d["session"] == session))


def x_of(d, r):
    return torch.from_numpy(np.concatenate([d["eeg"][r], d["eye"][r]], 1))


@torch.no_grad()
def forward_eval(model, x):
    """Logits and fused features (eval mode), in chunks."""
    model.eval()
    out = []
    for xb in x.split(4096):
        xb = xb.to(DEVICE)
        fused = model.fuse_features(model.base_network(xb[:, :EEG_DIM]), model.base_network_eye(xb[:, EEG_DIM:]))
        out.append((model.classifier(fused).cpu(), fused.cpu()))
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out]).numpy()


def scores(y, prob):
    pred = prob.argmax(1)
    return {"acc": float((pred == y).mean() * 100), "macro_f1": float(f1_score(y, pred, average="macro") * 100),
            "auc": float(roc_auc_score(y, prob, multi_class="ovr") * 100)}


def clip_means(v, trial):
    clips = np.unique(trial)
    return clips, np.stack([v[trial == c].mean(0) for c in clips])


def retrieval(src_v, src_trial, src_y, tgt_v, tgt_trial, tgt_y, same_clips):
    """Nearest source clip prototype (cosine) of each target clip mean. emotion: its label is the target's.
    If the clips are the same (arm S): clip = it is the target's own clip (chance 1/24); clip_within = the same,
    among the 6 prototypes of the target's emotion (chance 1/6), i.e. clip identity beyond emotion."""
    sc, sp = clip_means(src_v, src_trial)
    tc, tp = clip_means(tgt_v, tgt_trial)
    s_lab = np.array([src_y[src_trial == c][0] for c in sc])
    t_lab = np.array([tgt_y[tgt_trial == c][0] for c in tc])
    unit = lambda a: (a - a.mean(0)) / np.linalg.norm(a - a.mean(0), axis=1, keepdims=True)
    sim = unit(tp) @ unit(sp).T
    out = {"emotion": float((s_lab[sim.argmax(1)] == t_lab).mean() * 100)}
    if same_clips:
        out["clip"] = float((sc[sim.argmax(1)] == tc).mean() * 100)
        within = np.where(s_lab[None] == t_lab[:, None], sim, -np.inf)
        out["clip_within"] = float((sc[within.argmax(1)] == tc).mean() * 100)
    return out


def run_one(d, k, i, j, seed, a, out_dir):
    setup_seed(seed)
    src, tgt = rows(d, [p for p in range(1, 16) if p != k], i), rows(d, [k], j)
    xs, xt = x_of(d, src), x_of(d, tgt)
    ys = F.one_hot(torch.from_numpy(d["y"][src]), N_CLASS).float()
    src_loader = DataLoader(TensorDataset(xs, ys), a.batch, shuffle=True, drop_last=True)
    tgt_loader = DataLoader(TensorDataset(xt), a.batch, shuffle=True, drop_last=True)  # no target labels
    model = SDA_DDA_3.Transfer_Net(N_CLASS, transfer_loss="mmd", base_net="CFE", base_net_eye="CFE_eye",
                                   num_hiddens=a.hidden, num_heads=a.heads, eye_in_dim=xt.shape[1] - EEG_DIM).to(DEVICE)
    m = model
    if a.no_align:
        zero = torch.zeros((), device=DEVICE)
        model.adapt_loss = SDA_DDA_3.cmmd_5.cmmd = lambda *_: zero
    opt = torch.optim.Adam([{"params": m.base_network.parameters(), "lr": a.lr * 0.1},
                            {"params": m.base_network_eye.parameters(), "lr": a.lr * 0.1},
                            {"params": m.self_attention_eeg.parameters(), "lr": a.lr},
                            {"params": m.self_attention_eye.parameters(), "lr": a.lr},
                            {"params": m.cross_attention.parameters(), "lr": a.lr},
                            *([{"params": m.classifier.parameters(), "lr": a.lr * a.classifier_lr}] if a.classifier_lr else [])],
                           lr=a.lr, weight_decay=a.weight_decay)  # classifier: missing in main_.py (0 = as published)
    yt = d["y"][tgt]
    curve, t0 = [], time.time()
    for e in range(a.epochs):
        model.train()
        losses = []
        for (xb, yb), (xtb,) in zip(src_loader, tgt_loader):  # min(len) batches per epoch, as in main_.py
            xb, yb, xtb = xb.to(DEVICE), yb.to(DEVICE), xtb.to(DEVICE)
            pred, transfer, cmmd = model(e, xb, xtb, yb)
            clf = F.cross_entropy(pred, yb)
            loss = clf + transfer + cmmd
            opt.zero_grad(), loss.backward(), opt.step()
            losses.append([clf.item(), transfer.item(), cmmd.item()])
        if (e + 1) % a.log_every == 0 or e + 1 == a.epochs:  # logged only, never used to choose anything
            logits, _ = forward_eval(model, xt)
            st = model.match_weighting.get_stats(e)
            curve.append({"epoch": e + 1, **dict(zip(("clf", "mmd", "cmmd"), np.mean(losses, 0).round(5).tolist())),
                          **scores(yt, logits.softmax(1).numpy()), "ema_mu": st["mu"], "ema_class_dist": st["class_dist"]})
    logits, ft = forward_eval(model, xt)
    prob = logits.softmax(1).numpy()
    _, fs = forward_eval(model, xs)
    pred, trial = prob.argmax(1), d["trial"][tgt]
    clips = np.unique(trial)
    vote = np.array([np.bincount(pred[trial == c], minlength=N_CLASS).argmax() for c in clips])
    clip_y = np.array([yt[trial == c][0] for c in clips])
    same = i == j
    raw_s, raw_t = xs.numpy(), xt.numpy()
    rec = {"target": k, "train_session": i, "test_session": j, "arm": "S" if same else "U", "seed": seed,
           **scores(yt, prob), "f1_per_class": (f1_score(yt, pred, average=None, labels=range(N_CLASS)) * 100).round(2).tolist(),
           "confusion": confusion_matrix(yt, pred, labels=range(N_CLASS)).tolist(),
           "clip_vote_acc": float((vote == clip_y).mean() * 100),
           "clip_consistency": float(np.mean([(pred[trial == c] == v).mean() for c, v in zip(clips, vote)]) * 100),
           **{f"ret_fused_{key}": v for key, v in retrieval(fs, d["trial"][src], d["y"][src], ft, trial, yt, same).items()},
           **{f"ret_input_{key}": v for key, v in retrieval(raw_s, d["trial"][src], d["y"][src], raw_t, trial, yt, same).items()},
           "seconds": round(time.time() - t0, 1), "curve": curve, "config": vars(a) | {"data": str(a.data)}}
    name = f"t{k:02d}_i{i}_j{j}_seed{seed}"
    np.savez_compressed(out_dir / "preds" / f"{name}.npz", row=tgt, prob=prob.astype(np.float16))
    if a.save_model:
        torch.save({n: v.cpu() for n, v in model.state_dict().items()}, out_dir / "models" / f"{name}.pt")
    return rec


def pack(out_dir):
    """Move preds/ and models/ into preds.zip and models.zip (added to if they exist): few files to download."""
    for folder in (out_dir / "preds", out_dir / "models"):
        files = sorted(folder.glob("*"))
        if files:
            with zipfile.ZipFile(f"{folder}.zip", "a", zipfile.ZIP_DEFLATED) as z:
                for f in files:
                    z.write(f, f.name)
            for f in files:
                f.unlink()
            folder.rmdir()


def bootstrap(x, n=10000):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def summary(out_dir):
    import pandas as pd
    from scipy.stats import wilcoxon
    recs = [json.loads(l) for l in (out_dir / "runs.jsonl").read_text().splitlines() if l.strip()]
    t = pd.DataFrame(recs)
    cols = [c for c in ["acc", "macro_f1", "auc", "clip_vote_acc", "clip_consistency", "ret_fused_emotion",
                        "ret_input_emotion", "ret_fused_clip", "ret_input_clip", "ret_fused_clip_within",
                        "ret_input_clip_within"] if c in t]
    person = t.groupby(["arm", "target"])[cols].mean()
    person.to_csv(out_dir / "per_person.csv")
    t.drop(columns=["curve", "config", "confusion", "f1_per_class"]).to_csv(out_dir / "per_run.csv", index=False)
    align = "no alignment" if recs[0]["config"].get("no_align") else "with alignment"
    lines = [f"HADUA ({align}), SEED-IV cross-day, final epoch of {recs[0]['config']['epochs']}, {len(t)} runs; mean over "
             "(day pair, seed) per person, then over persons [95% bootstrap over persons]; chance: emotion 25,"
             " clip 4.2, clip_within 16.7"]
    for arm in ("U", "S"):
        if arm not in person.index.get_level_values(0):
            continue
        p = person.loc[arm]
        lines.append(f"arm {arm} ({'target day != source day' if arm == 'U' else 'same day, same clips'}), n = {len(p)} persons")
        for c in cols:
            if p[c].notna().any():
                lo, hi = bootstrap(p[c].dropna())
                lines.append(f"  {c:24s} {p[c].mean():6.2f} [{lo:6.2f}, {hi:6.2f}]")
    if {"U", "S"} <= set(person.index.get_level_values(0)):
        both = person.loc["S"].index.intersection(person.loc["U"].index)
        lines.append(f"S - U (clip-identity inflation), n = {len(both)} persons")
        for c in ["acc", "macro_f1", "auc", "clip_vote_acc", "ret_fused_emotion", "ret_input_emotion"]:
            diff = person.loc["S"].loc[both, c] - person.loc["U"].loc[both, c]
            lo, hi = bootstrap(diff)
            p_val = wilcoxon(diff).pvalue if len(diff) > 5 and diff.abs().sum() > 0 else float("nan")
            lines.append(f"  {c:24s} {diff.mean():+6.2f} [{lo:+6.2f}, {hi:+6.2f}], Wilcoxon p = {p_val:.4f}")
    text = "\n".join(lines)
    (out_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None, help="folder with seed4_features.npz (default: search)")
    ap.add_argument("--out", default=None, help="default: hadua_seed4 (hadua_noalign with --no-align) in /kaggle/working or code/outputs")
    ap.add_argument("--targets", nargs="+", type=int, default=list(range(1, 16)))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=["U", "S"], choices=["U", "S"])
    ap.add_argument("--log-every", type=int, default=10, help="epochs between logged target scores (never used to choose)")
    ap.add_argument("--no-align", action="store_true", help="MMD and CMMD losses off")
    ap.add_argument("--save-model", action="store_true", help="final weights of every run in models/")
    ap.add_argument("--pack", action="store_true", help="at the end, preds/ and models/ become one zip each")
    ap.add_argument("--summary", action="store_true", help="only summarise finished runs")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = ap.parse_args()
    base = Path("/kaggle/working") if Path("/kaggle/working").exists() else HERE.parents[1] / "outputs"
    out = Path(a.out or base / ("hadua_noalign" if a.no_align else "hadua_seed4"))
    if not a.summary:
        for folder in ("preds", "models") if a.save_model else ("preds",):
            (out / folder).mkdir(parents=True, exist_ok=True)
        d = seed4_data.load(a.data)
        a.data = str(seed4_data.find_data(a.data))
        log = out / "runs.jsonl"
        old = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
        if any(r["config"].get("no_align", False) != a.no_align for r in old):
            sys.exit(f"{out} holds runs of the other version (with / without alignment): use another --out")
        done = {(r["target"], r["train_session"], r["test_session"], r["seed"]) for r in old}
        todo = [(k, i, j, s) for s in a.seeds for i in (1, 2, 3) for j in (1, 2, 3) for k in a.targets
                if ("S" if i == j else "U") in a.arms and (k, i, j, s) not in done]
        print(f"{len(todo)} runs to do, {len(done)} done, device {DEVICE}, output {out}", flush=True)
        for n, key in enumerate(todo, 1):
            rec = run_one(d, *key, a, out)
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{n}/{len(todo)}] target {key[0]:2d} day {key[1]}->{key[2]} seed {key[3]}: acc {rec['acc']:.2f}"
                  f" macro-F1 {rec['macro_f1']:.2f}  {rec['seconds']}s", flush=True)
        if a.pack:
            pack(out)
    summary(out)
