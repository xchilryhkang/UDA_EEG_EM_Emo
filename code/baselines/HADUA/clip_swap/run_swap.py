"""Clip swap: what is a shared clip worth to HADUA, and does alignment make it worth more? See EXPERIMENT.md.

  python run_swap.py               # with alignment: 15 persons x 3 days x 2 halves, seed 0 = 90 runs, then the summary
  python run_swap.py --no-align    # the same with the MMD and CMMD losses at 0
  python run_swap.py --summary     # summary of the finished runs only (add --no-align for that version)
  python run_swap.py --compare     # both versions finished: E, D and the verdict

Run (k, j, half): source = the 14 other persons on day j, only the 12 clips of this half, labelled; target = person k on
day j, all 24 clips, unlabelled. Everything else is run_seed4.py, which is imported and not changed.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_seed4 as R  # noqa: E402

SAME = ("no_align", *R.DEFAULTS)  # settings that must not differ inside one folder


def halves(d, k, j):
    """{1: clips, 2: clips} of day j: clips 1, 3, 5 / 2, 4, 6 of each emotion in showing order (labels of source persons)."""
    r = R.rows(d, [p for p in range(1, 16) if p != k], [j])
    label = pd.DataFrame({"trial": d["trial"][r], "y": d["y"][r]}).drop_duplicates().sort_values("trial")
    assert len(label) == 24 and (label.y.value_counts() == 6).all()
    rank = label.groupby("y").cumcount()
    return {h: label.trial[rank % 2 == h - 1].to_numpy() for h in (1, 2)}


def split(d, k, j, half):
    src, tgt = R.split(d, k, j, seen=True)
    src = src[np.isin(d["trial"][src], halves(d, k, j)[half])]
    assert len(set(zip(d["subject"][src], d["trial"][src]))) == 14 * 12
    return src, tgt


def run_one(d, k, j, half, seed, a, out):
    t0 = time.time()
    src, tgt = split(d, k, j, half)
    model, epochs, logits, curve = R.train(R.x_of(d, src), torch.from_numpy(d["y"][src]), R.x_of(d, tgt), seed, a)
    name, trial = f"k{k:02d}_j{j}_h{half}_seed{seed}", d["trial"][tgt]
    np.savez_compressed(out / "preds" / f"{name}.npz", row=tgt, epochs=epochs, logits=logits)
    if a.save_model:
        torch.save({n: v.cpu() for n, v in model.state_dict().items()}, out / "models" / f"{name}.pt")
    logp = torch.from_numpy(logits[-1]).log_softmax(1).numpy()
    clip = [logp[trial == c].mean(0) for c in range(1, 25)]  # as run_seed4.scores
    return {"target": k, "test_day": j, "half": half, "seed": seed, "shared": np.isin(range(1, 25), d["trial"][src]).tolist(),
            "y": [int(d["y"][tgt][trial == c][0]) for c in range(1, 25)], "guess": [int(v.argmax()) for v in clip],
            "clip_logp": np.round(clip, 5).tolist(), "loss_curve": curve, "seconds": round(time.time() - t0, 1),
            "config": vars(a) | {"data": str(a.data)}}


def pair(recs):
    """One row per (person, day, seed): macro-F1 and accuracy over the 24 clips, each clip guessed by the network whose
    source had it (shared) and by the other one (new). Incomplete pairs are left out."""
    by, rows = {(r["target"], r["test_day"], r["seed"], r["half"]): r for r in recs}, []
    for k, j, s in sorted({key[:3] for key in by}):
        two = [by.get((k, j, s, h)) for h in (1, 2)]
        if None in two:
            continue
        y, guess, has = np.array(two[0]["y"]), np.array([r["guess"] for r in two]), np.array([r["shared"] for r in two])
        assert (has.sum(0) == 1).all() and two[0]["y"] == two[1]["y"]  # each clip: in the source of exactly one network
        row = {"target": k, "test_day": j, "seed": s}
        for name, use in (("shared", has), ("new", ~has)):
            g = guess[use.argmax(0), np.arange(24)]
            row |= {f"{name}_f1": 100 * f1_score(y, g, average="macro", labels=range(4), zero_division=0), f"{name}_acc": 100 * (g == y).mean()}
        rows.append(row)
    return pd.DataFrame(rows)


def ci(v):
    v = np.asarray(v, float)
    lo, hi = np.percentile(v[np.random.default_rng(0).integers(0, len(v), (10000, len(v)))].mean(1), [2.5, 97.5])
    return v.mean(), lo, hi


def text(v, sign=True):
    f = "+.2f" if sign else ".2f"
    m, lo, hi = ci(v)
    return f"{m:{f}} [{lo:{f}}, {hi:{f}}]" + (f"  above 0 in {(np.asarray(v) > 0).sum()}/{len(v)}" if sign else "")


def load(out):
    return [json.loads(l) for l in (out / "runs.jsonl").read_text().splitlines() if l.strip()]


def summary(out):
    recs = load(out)
    t = pair(recs)
    if t.empty:
        return print("no (person, day) with both halves yet")
    t.to_csv(out / "per_pair.csv", index=False)
    p = t.groupby("target")[["shared_f1", "new_f1", "shared_acc", "new_acc"]].mean()
    p["E_f1"], p["E_acc"] = p.shared_f1 - p.new_f1, p.shared_acc - p.new_acc
    p.to_csv(out / "per_person.csv")
    lines = [f"HADUA clip swap, {'no alignment loss' if recs[0]['config']['no_align'] else 'with alignment'}: {len(recs)} runs, {len(t)} pairs,"
             f" {len(p)} persons, seeds {sorted(t.seed.unique().tolist())}; mean per person, [95% bootstrap over persons]"]
    for m, name in (("f1", "clip macro-F1"), ("acc", "clip accuracy")):
        lines.append(f"  {name}: shared {text(p[f'shared_{m}'], False)}, new {text(p[f'new_{m}'], False)}, E = shared - new {text(p[f'E_{m}'])}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def compare(with_align, without):
    a, b = load(with_align), load(without)
    diff = [c for c in R.DEFAULTS if a[0]["config"][c] != b[0]["config"][c]]
    assert not diff and not a[0]["config"]["no_align"] and b[0]["config"]["no_align"], f"wrong folders or settings differ: {diff}"
    key = ["target", "test_day", "seed"]
    t = pair(a).merge(pair(b), on=key, suffixes=("_with", "_without"), validate="1:1")
    p = t.groupby("target").mean(numeric_only=True)
    lines = [f"{len(t)} (person, day, seed) in both versions, {len(p)} persons, seeds {sorted(t.seed.unique().tolist())}"]
    for m, name in (("f1", "clip macro-F1"), ("acc", "clip accuracy")):
        E = {v: p[f"shared_{m}_{v}"] - p[f"new_{m}_{v}"] for v in ("with", "without")}
        D = E["with"] - E["without"]
        lines += [f"{name}", *(f"  {v:7s} alignment: shared {text(p[f'shared_{m}_{v}'], False)}, new {text(p[f'new_{m}_{v}'], False)}, E {text(E[v])}" for v in E),
                  *(f"  alignment gain on {c} clips: {text(p[f'{c}_{m}_with'] - p[f'{c}_{m}_without'])}" for c in ("shared", "new")), f"  D = E with - E without: {text(D)}"]
        if m == "f1":
            (_, e_lo, _), (d_mean, d_lo, d_hi) = ci(E["with"]), ci(D)
            verdict = ("E not shown above 0: a shared clip is not shown to help" if e_lo <= 0 else
                       "E > 0 and D > 0: shared clips help, and alignment makes them worth more" if d_lo > 0 else
                       "E > 0 and D < 0: shared clips help, and alignment makes them worth LESS" if d_hi < 0 else
                       "E > 0, D not decided: shared clips help, no evidence that alignment adds to it"
                       + ("; D is positive: run seeds 1 and 2 of both versions" if d_mean > 0 and t.seed.nunique() == 1 else ""))
    lines.append(f"Verdict (rule of EXPERIMENT.md, macro-F1): {verdict}")
    if len(t) != 45 * t.seed.nunique():
        lines.append("INCOMPLETE: not every (person, day) is there, do not read the verdict")
    (with_align / "compare.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = R.parser()
    ap.description, ap.epilog = __doc__, "--seen has no meaning here"
    ap.add_argument("--compare", action="store_true", help="read both versions and apply the rule")
    a = ap.parse_args()
    a.seeds, a.seen = a.seeds or [0], True
    base = Path("/kaggle/working") if Path("/kaggle/working").exists() else HERE.parents[2] / "outputs"
    if a.compare:
        sys.exit(compare(base / "hadua_swap", base / "hadua_swap_noalign"))
    out = Path(a.out or base / f"hadua_swap{'_noalign' * a.no_align}")
    if not a.summary:
        for folder in ("preds", "models") if a.save_model else ("preds",):
            (out / folder).mkdir(parents=True, exist_ok=True)
        d = R.seed4_data.load(a.data)
        a.data = str(R.seed4_data.find_data(a.data))
        old = load(out) if (out / "runs.jsonl").exists() else []
        if any(r["config"][key] != getattr(a, key) for r in old for key in SAME):
            sys.exit(f"{out} holds runs with other settings: use another --out")
        done = {(r["target"], r["test_day"], r["half"], r["seed"]) for r in old}
        todo = [key for s in a.seeds for j in a.days for k in a.targets for h in (1, 2) if (key := (k, j, h, s)) not in done]
        print(f"{len(todo)} runs to do, {len(done)} done, device {R.DEVICE}, output {out}", flush=True)
        for n, key in enumerate(todo, 1):
            rec = run_one(d, *key, a, out)
            with (out / "runs.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{n}/{len(todo)}] k {key[0]:2d} j {key[1]} half {key[2]} seed {key[3]}: source loss {rec['loss_curve'][-1][0]:.3f}  {rec['seconds']}s", flush=True)
        if a.pack:
            R.pack(out)
    summary(out)
