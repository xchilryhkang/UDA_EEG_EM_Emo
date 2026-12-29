"""Paired comparison of two configurations on the 15 test subjects. Both need `scripts.evaluate --test` first.

  python -m scripts.compare new old             differences are new - old
  python -m scripts.compare new old --by loss   epochs chosen by the validation loss (evaluate --by loss --test first)
"""
import argparse

import pandas as pd

from src.evaluation.select_epoch import CRITERIA
from src.evaluation.stats import compare
from src.utils.io import OUTPUTS_DIR


def compare_folders(a, b, outputs_dir=OUTPUTS_DIR, by="macro_f1"):
    end = "" if by == "macro_f1" else f"_by_{by}"
    files = [outputs_dir / name / "tables" / f"test_per_subject{end}.csv" for name in (a, b)]
    for f in files:
        if not f.exists():
            raise SystemExit(f"{f} is missing: run scripts.evaluate {f.parents[1].name} --test --by {by}")
    table = compare(*(pd.read_csv(f, index_col=["arm", "target"]) for f in files))
    out = outputs_dir / "compare" / f"{a}_vs_{b}{end}.csv"
    out.parent.mkdir(exist_ok=True)
    table.to_csv(out, index=False)
    print(f"{a} - {b}, percentage points, paired over persons, epoch chosen by validation {by}\n" + table.round(4).to_string(index=False))
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--by", choices=CRITERIA, default="macro_f1")
    args = ap.parse_args()
    compare_folders(args.a, args.b, by=args.by)
