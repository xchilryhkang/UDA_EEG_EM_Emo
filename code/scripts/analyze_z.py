"""Q1 and Q2 on z for two configurations trained with --save weights (logs/decisions.md, 2026-12-26).

  python -m scripts.analyze_z eeg1_mlp_em_mix_lr1e-4 eeg1_mlp_em_lr1e-4 --jobs 4     differences are first - second

For every U result: the weights at the epoch chosen on validation macro-F1, z (fusion output) of the target and of the 12
training persons in the test session. Writes outputs/analysis_z/<first>_vs_<second>/.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.dataloader.splits import load_splits
from src.evaluation.metrics import score_table
from src.evaluation.select_epoch import choose_epochs
from src.evaluation.stats import interval
from src.evaluation.z_analysis import clip_means, clip_probe, distance_to_group
from src.models import build_model
from src.utils.io import OUTPUTS_DIR, load_config, read_runs

MEASURES = ["r", "d", "s", "probe"]
_data = None


@torch.no_grad()
def fusion_z(model, X_eeg, X_eye):
    model.eval()
    return model.fusion(model.eeg(torch.from_numpy(X_eeg)), model.em(torch.from_numpy(X_eye))).numpy()


def analyse_run(name, stem, results):
    """results: rows of chosen_epochs (arm U) of one run. Returns one dict per result."""
    global _data
    torch.set_num_threads(2)
    if _data is None:
        _data = normalize(load_seed4()), load_splits()
    data, splits = _data
    folder = OUTPUTS_DIR / name
    weights = torch.load(folder / "runs" / stem / "weights.pt")
    model = build_model(load_config(folder / "config.yaml"))
    out = []
    for r in results:
        model.load_state_dict(weights[r["epoch"]])
        train_people = list(splits.subjects[r["target"]]["train"])
        persons = train_people + [r["target"]]
        rows = np.flatnonzero(np.isin(data.subject, persons) & (data.session == r["test_session"]) & data.has_eye)
        z = fusion_z(model, data.X_eeg[rows], data.X_eye[rows])
        person, clip, label = data.subject[rows], data.trial[rows], data.y[rows]
        clips = np.unique(clip)
        d, s, ratio = distance_to_group(clip_means(z, person, clip, persons, clips), len(persons) - 1)
        probes = []
        for emotion in np.unique(label):
            own = label == emotion
            tr, te = own & (person != r["target"]), own & (person == r["target"])
            probes.append(clip_probe(z[tr], clip[tr], z[te], clip[te]))
        out.append({**r, "r": np.nanmean(ratio), "d": np.nanmean(d), "s": np.nanmean(s), "probe": np.mean(probes),
                    "clips": int(np.isfinite(ratio).sum())})
    return out


def results_of(name):
    folder = OUTPUTS_DIR / name
    chosen = choose_epochs(score_table(read_runs(folder), "val"), load_splits())
    chosen = chosen[chosen.arm == "U"]
    chosen["stem"] = [f"train{a}_t{b:02d}_seed{c}" for a, b, c in chosen[["train_session", "target", "seed"]].values]
    missing = [s for s in chosen.stem.unique() if not (folder / "runs" / s / "weights.pt").exists()]
    if missing:
        raise SystemExit(f"{name}: {len(missing)} runs have no weights.pt; train with --save weights")
    return chosen


def analyse(name, jobs):
    chosen = results_of(name)
    columns = ["train_session", "target", "seed", "test_session", "epoch"]
    with ProcessPoolExecutor(jobs) as pool:
        futures = [pool.submit(analyse_run, name, stem, g[columns].to_dict("records")) for stem, g in chosen.groupby("stem")]
        return pd.DataFrame([row for f in futures for row in f.result()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    out = OUTPUTS_DIR / "analysis_z" / f"{args.a}_vs_{args.b}"
    out.mkdir(parents=True, exist_ok=True)
    per_person = {}
    for name in (args.a, args.b):
        table = analyse(name, args.jobs)
        table.to_csv(out / f"per_result_{name}.csv", index=False)
        per_person[name] = table.groupby("target")[MEASURES].mean()  # 6 session orders x 3 seeds -> one number
    a, b = per_person[args.a], per_person[args.b]
    lines = [f"{args.a} (first) vs {args.b} (second), arm U, one number per target person (n = {len(a)})",
             "r = distance to the group / spread of the group (Q1); d, s in z units; probe = clip accuracy, chance 16.7%"]
    rows = []
    for m in MEASURES:
        diff = a[m] - b[m]
        lo, hi = interval(diff)
        rows.append(dict(measure=m, first=a[m].mean(), second=b[m].mean(), diff=diff.mean(), lo=lo, hi=hi,
                         lower_in_first=int((diff < 0).sum()), n=len(diff), p=wilcoxon(diff).pvalue))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    pd.concat({args.a: a, args.b: b}, axis=1).to_csv(out / "per_person.csv")
    text = "\n".join(lines) + "\n\n" + summary.round(4).to_string(index=False)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
