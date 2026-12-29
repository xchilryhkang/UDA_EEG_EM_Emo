"""Choice of the epoch, protocol_v2.md section 4. Only validation scores enter this file."""
import pandas as pd

from src.evaluation.metrics import KEY

CRITERIA = {"macro_f1": "max", "loss": "min"}  # protocol v2 uses macro_f1; loss is under comparison (2026-12-26)


def choose_epochs(val, splits, by="macro_f1"):
    """val: score_table of the validation subjects. One row per result (arm, test session) of every run.

    The epoch has the highest macro-F1 (by="macro_f1") or the lowest mean cross-entropy (by="loss"), averaged over the
    validation subjects and sessions; the smaller epoch wins a tie. The validation macro-F1 and loss at that epoch are
    returned as well (the loss only when val has it).
    """
    columns = ["macro_f1"] + (["loss"] if "loss" in val else [])
    if by not in columns:
        raise ValueError(f"cannot choose by {by}: the validation table has {columns}")
    curves = val.groupby([*KEY, "session", "epoch"])[columns].mean().unstack("epoch").sort_index(axis=1)
    chosen = []
    for key, of_run in curves.groupby(level=KEY):
        for r in splits.results[key[0]]:
            curve = of_run.droplevel(KEY).loc[list(r.val_sessions)].mean().round(12)  # (column, epoch) -> value
            target = curve[by]
            epoch = int(target.idxmax() if CRITERIA[by] == "max" else target.idxmin())
            chosen.append([*key, r.arm, r.test_session, epoch, *(curve[c][epoch] for c in columns)])
    return pd.DataFrame(chosen, columns=[*KEY, "arm", "test_session", "epoch", *(f"val_{c}" for c in columns)])
