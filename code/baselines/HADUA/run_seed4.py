"""HADUA on SEED-IV under protocol v3 (PROTOCOL.md). One command runs everything, resumes, and writes the summary.

  python run_seed4.py                          # 225 runs (15 persons x 3 days x seeds 0-4), then the summary
  python run_seed4.py --data /kaggle/input/x  # folder with seed4_features.npz and seed4_meta.csv
  python run_seed4.py --summary               # summary of the finished runs only

Run (k, j, seed): source = the 14 other persons on the two other days, labelled; target = person k on day j, unlabelled,
used to adapt and then scored. Fixed 200 epochs, last epoch scored, no validation.
--no-align: the MMD and CMMD losses are 0, all else equal ("no alignment loss", not "no adaptation").
--seen: analysis only, the original setup within one day: source = the 14 other persons on day j, target = person k on
the same day (clips the source has seen); 45 runs, seed 0.
On Kaggle: see DEVIATIONS.md. Runs before 2026-12-31 (one source day, arms U and S): this file at commit 967c315.
"""
import argparse
import json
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
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_CLASS, EEG_DIM, EVERY = 4, 310, 10  # EVERY: epochs between saved predictions
# classifier_lr: multiple of lr. 0.1 = 5e-3, the encoders' lr. The published code leaves the classifier untrained (0).
DEFAULTS = dict(epochs=200, batch=128, lr=0.05, weight_decay=1e-3, heads=16, hidden=128, classifier_lr=0.1)


def setup_seed(seed):
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed), torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True


def rows(d, persons, days):
    return np.flatnonzero(np.isin(d["subject"], persons) & np.isin(d["session"], days))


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


def split(d, k, j, seen=False):
    """Rows of the source and of the target, checked (protocol v3, section 10)."""
    days = [j] if seen else [s for s in (1, 2, 3) if s != j]
    src, tgt = rows(d, [p for p in range(1, 16) if p != k], days), rows(d, [k], j)
    clips = lambda r: len(np.unique(np.stack([d["subject"][r], d["session"][r], d["trial"][r]]), axis=1).T)
    assert clips(src) == 14 * len(days) * 24 and clips(tgt) == 24
    assert k not in d["subject"][src] and (j in d["session"][src]) == seen
    return src, tgt


def train(xs, ys, xt, seed, a):
    """Trains on the labelled source and the unlabelled target. Returns the model, the epochs, the target logits at
    each of them (epochs, windows, 4) and the mean losses (clf, mmd, cmmd) of those epochs."""
    setup_seed(seed)
    src_loader = DataLoader(TensorDataset(xs, F.one_hot(ys, N_CLASS).float()), a.batch, shuffle=True, drop_last=True)
    tgt_loader = DataLoader(TensorDataset(xt), a.batch, shuffle=True, drop_last=True)
    m = SDA_DDA_3.Transfer_Net(N_CLASS, transfer_loss="mmd", base_net="CFE", base_net_eye="CFE_eye",
                               num_hiddens=a.hidden, num_heads=a.heads, eye_in_dim=xt.shape[1] - EEG_DIM).to(DEVICE)
    if a.no_align:
        zero = torch.zeros((), device=DEVICE)
        m.adapt_loss = SDA_DDA_3.cmmd_5.cmmd = lambda *_: zero
    lrs = {m.base_network: 0.1, m.base_network_eye: 0.1, m.self_attention_eeg: 1, m.self_attention_eye: 1,
           m.cross_attention: 1, **({m.classifier: a.classifier_lr} if a.classifier_lr else {})}
    opt = torch.optim.Adam([{"params": p.parameters(), "lr": a.lr * f} for p, f in lrs.items()], weight_decay=a.weight_decay)
    epochs, logits, curve = [], [], []
    for e in range(a.epochs):
        m.train()
        losses = []
        for (xb, yb), (xtb,) in zip(src_loader, tgt_loader):  # min(len) batches per epoch, as in main_.py
            pred, mmd, cmmd = m(e, xb.to(DEVICE), xtb.to(DEVICE), yb.to(DEVICE))
            clf = F.cross_entropy(pred, yb.to(DEVICE))
            opt.zero_grad(), (clf + mmd + cmmd).backward(), opt.step()
            losses.append(torch.stack([clf, mmd, cmmd]).detach())
        if (e + 1) % EVERY == 0 or e + 1 == a.epochs:
            epochs.append(e + 1), logits.append(forward_eval(m, xt)[0].numpy())
            curve.append(torch.stack(losses).mean(0).cpu().numpy().round(5).tolist())
    return m, epochs, np.stack(logits), curve


def scores(logits, y, trial):
    """Clip: mean log probability of its windows. Window scores beside it."""
    logp = torch.from_numpy(logits).log_softmax(1).numpy()
    clips = np.unique(trial)
    cy, cp = np.array([y[trial == c][0] for c in clips]), np.array([logp[trial == c].mean(0).argmax() for c in clips])
    f1 = lambda t, p: float(f1_score(t, p, average="macro", labels=range(N_CLASS), zero_division=0) * 100)
    wp = logp.argmax(1)
    return {"clip_f1": f1(cy, cp), "clip_acc": float((cy == cp).mean() * 100), "win_f1": f1(y, wp),
            "win_acc": float((y == wp).mean() * 100), "clip_confusion": confusion_matrix(cy, cp, labels=range(N_CLASS)).tolist()}


def run_one(d, k, j, seed, a, out_dir):
    t0 = time.time()
    src, tgt = split(d, k, j, a.seen)
    model, epochs, logits, curve = train(x_of(d, src), torch.from_numpy(d["y"][src]), x_of(d, tgt), seed, a)
    y, trial = d["y"][tgt], d["trial"][tgt]  # target labels: only here, after training
    name = f"k{k:02d}_j{j}_seed{seed}"
    np.savez_compressed(out_dir / "preds" / f"{name}.npz", row=tgt, epochs=epochs, logits=logits)
    if a.save_model:
        torch.save({n: v.cpu() for n, v in model.state_dict().items()}, out_dir / "models" / f"{name}.pt")
    return {"target": k, "test_day": j, "seed": seed, **scores(logits[-1], y, trial),
            "epochs": epochs, "clip_f1_curve": [scores(l, y, trial)["clip_f1"] for l in logits], "loss_curve": curve,
            "seconds": round(time.time() - t0, 1), "config": vars(a) | {"data": str(a.data)}}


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


def summary(out_dir):
    import pandas as pd
    recs = [json.loads(l) for l in (out_dir / "runs.jsonl").read_text().splitlines() if l.strip()]
    t, c = pd.DataFrame(recs), recs[0]["config"]
    t["oracle_clip_f1"] = t["clip_f1_curve"].map(max)
    cols = ["clip_f1", "clip_acc", "win_f1", "win_acc", "oracle_clip_f1"]
    person = t.groupby("target")[cols].mean()
    person.to_csv(out_dir / "per_person.csv")
    t[["target", "test_day", "seed", *cols, "seconds"]].to_csv(out_dir / "per_run.csv", index=False)
    boot = person.to_numpy()[np.random.default_rng(0).integers(0, len(person), (10000, len(person)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    lines = [f"HADUA ({'no alignment loss' if c['no_align'] else 'with alignment'}{', SEEN clips, analysis only' if c['seen'] else ''}),"
             f" protocol v3, epoch {c['epochs']}, {len(t)} runs, {len(person)} persons, seeds {sorted(t['seed'].unique().tolist())};"
             " mean over (day, seed) per person, then mean +- SD over persons [95% bootstrap over persons]"]
    lines += [f"  {n:15s} {person[n].mean():6.2f} +- {person[n].std():5.2f} [{lo[i]:6.2f}, {hi[i]:6.2f}]"
              + ("  (best epoch of each run by target score: never in the main table)" if n.startswith("oracle") else "")
              for i, n in enumerate(cols)]
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None, help="folder with seed4_features.npz (default: search)")
    ap.add_argument("--out", default=None, help="default: hadua_v3[_noalign][_seen] in /kaggle/working or code/outputs")
    ap.add_argument("--targets", nargs="+", type=int, default=list(range(1, 16)))
    ap.add_argument("--days", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: 0 1 2 3 4 (with --seen: 0)")
    ap.add_argument("--no-align", action="store_true", help="MMD and CMMD losses off")
    ap.add_argument("--seen", action="store_true", help="analysis: source and target on the same day j")
    ap.add_argument("--save-model", action="store_true", help="final weights of every run in models/")
    ap.add_argument("--pack", action="store_true", help="at the end, preds/ and models/ become one zip each")
    ap.add_argument("--summary", action="store_true", help="only summarise finished runs")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    a.seeds = a.seeds or ([0] if a.seen else [0, 1, 2, 3, 4])
    base = Path("/kaggle/working") if Path("/kaggle/working").exists() else HERE.parents[1] / "outputs"
    out = Path(a.out or base / f"hadua_v3{'_noalign' * a.no_align}{'_seen' * a.seen}")
    if not a.summary:
        for folder in ("preds", "models") if a.save_model else ("preds",):
            (out / folder).mkdir(parents=True, exist_ok=True)
        d = seed4_data.load(a.data)
        a.data = str(seed4_data.find_data(a.data))
        log = out / "runs.jsonl"
        old = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
        if any(r["config"].get(key) != getattr(a, key) for r in old for key in ("no_align", "seen", *DEFAULTS)):
            sys.exit(f"{out} holds runs with other settings: use another --out")
        done = {(r["target"], r["test_day"], r["seed"]) for r in old}
        todo = [key for s in a.seeds for j in a.days for k in a.targets if (key := (k, j, s)) not in done]
        print(f"{len(todo)} runs to do, {len(done)} done, device {DEVICE}, output {out}", flush=True)
        for n, key in enumerate(todo, 1):
            rec = run_one(d, *key, a, out)
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{n}/{len(todo)}] k {key[0]:2d} j {key[1]} seed {key[2]}: clip macro-F1 {rec['clip_f1']:.2f}"
                  f"  {rec['seconds']}s", flush=True)
        if a.pack:
            pack(out)
    summary(out)
