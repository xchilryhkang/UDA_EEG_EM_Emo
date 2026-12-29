"""Scores of one configuration.

  python -m scripts.evaluate linear           validation only: use this while choosing a design
  python -m scripts.evaluate linear --test    also the test subjects: only when the design is fixed
  python -m scripts.evaluate linear --by loss epoch chosen by the validation loss; files end in _by_loss
"""
import argparse

import pandas as pd

from src.dataloader.splits import iter_keys, load_splits
from src.evaluation.metrics import METRICS, score_table
from src.evaluation.select_epoch import CRITERIA, choose_epochs
from src.evaluation.stats import per_subject, summarise, test_results
from src.utils.io import OUTPUTS_DIR, load_config, read_runs

SHOWN = [0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200]  # epochs printed in the summary
BINS = [-1, 0, 2, 5, 10, 20, 40, 60, 80, 100, 1000]


def report(file, *blocks):
    """The same text on the screen and in the file."""
    text = "\n\n".join(blocks) + "\n"
    file.write_text(text, encoding="utf-8")
    print(text)


def evaluate(folder, with_test=False, by="macro_f1"):
    """by: criterion of the epoch choice (select_epoch.CRITERIA). macro_f1 writes the usual files, others add _by_<by>."""
    splits, runs = load_splits(), read_runs(folder)
    expected = {k.stem for k in iter_keys(splits, seeds=load_config(folder / "config.yaml")["seeds"])}
    done = len(expected & set(runs))
    if with_test and done < len(expected):
        raise SystemExit(f"{folder.name}: {done}/{len(expected)} runs. The test scores need all runs")
    title = f"{folder.name}: {done}/{len(expected)} runs" + ("" if done == len(expected) else "   *** INCOMPLETE ***")
    tables = folder / "tables"
    tables.mkdir(exist_ok=True)

    val = score_table(runs, "val")
    end = "" if by == "macro_f1" else f"_by_{by}"
    title += f"   epoch chosen by validation {by}"
    chosen = choose_epochs(val, splits, by)
    chosen.to_csv(tables / f"chosen_epochs{end}.csv", index=False)
    curve = 100 * val.groupby("epoch")[METRICS].mean()
    if "loss" in val:
        curve["loss"] = val.groupby("epoch")["loss"].mean()  # mean cross-entropy, not a percentage
    curve.round(4).to_csv(tables / "val_by_epoch.csv")
    at_chosen = chosen.groupby("arm")[[c for c in chosen if c.startswith("val_")]].mean()
    at_chosen["val_macro_f1"] *= 100
    report(folder / f"summary_val{end}.txt", title,
           "Validation at the chosen epochs (macro-F1 in %, loss = mean cross-entropy)\n" + at_chosen.round(4).to_string(),
           "Validation, mean by epoch (scores in %, loss as is); every epoch is in tables/val_by_epoch.csv\n"
           + curve[curve.index.isin(SHOWN)].round(3).to_string(),
           "Chosen epochs, number of results\n" + pd.crosstab(chosen["arm"], pd.cut(chosen["epoch"], BINS)).to_string())
    if with_test:
        results = test_results(chosen, score_table(runs, "test"))
        persons = per_subject(results)
        summary = summarise(persons)
        results.to_csv(tables / f"test_results{end}.csv", index=False)
        persons.to_csv(tables / f"test_per_subject{end}.csv")
        summary.round(3).to_csv(tables / f"test_summary{end}.csv", index=False)
        report(folder / f"summary_test{end}.txt", title,
               "Test, over persons (%)\n" + summary.round(2).to_string(index=False),
               "Test macro-F1 by test session (%)\n"
               + (100 * results.groupby(["arm", "test_session"])["macro_f1"].mean().unstack()).round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--by", choices=CRITERIA, default="macro_f1", help="criterion of the epoch choice")
    args = ap.parse_args()
    evaluate(OUTPUTS_DIR / args.name, args.test, args.by)
