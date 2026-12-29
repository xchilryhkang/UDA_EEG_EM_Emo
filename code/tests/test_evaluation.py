"""Metrics, choice of the epoch and statistics."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from scripts.compare import compare_folders
from scripts.evaluate import evaluate
from src.dataloader.splits import iter_keys, load_splits
from src.evaluation import stats
from src.evaluation.metrics import METRICS, count, scores
from src.evaluation.select_epoch import choose_epochs
from src.utils.io import append_run, lock_config

SPLITS = load_splits()


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    trial = np.repeat(np.arange(24), 30)
    y = trial % 4
    p = rng.dirichlet(np.ones(4), len(y)) + 0.3 * np.eye(4)[y]
    p /= p.sum(1, keepdims=True)
    got, pred = scores([count(y, p, trial)]).iloc[0], p.argmax(1)
    assert np.isclose(got["macro_f1"], f1_score(y, pred, average="macro"))
    assert np.isclose(got["acc"], accuracy_score(y, pred))
    assert np.isclose(got["bacc"], balanced_accuracy_score(y, pred))
    vote = [np.log(p[trial == c]).mean(0).argmax() == c % 4 for c in range(24)]
    assert np.isclose(got["clip_acc"], np.mean(vote))


def val_table(curves):
    """curves: {session: scores by epoch}, for train session 1, target 15; persons differ by +-0.1."""
    rows = [dict(train_session=1, target=15, seed=0, session=s, subject=p, epoch=e, macro_f1=v + sign * 0.1)
            for s, c in curves.items() for e, v in zip((5, 10, 20), c) for p, sign in ((13, 1), (14, -1))]
    return pd.DataFrame(rows).sample(frac=1, random_state=0)


def test_epoch_choice():
    chosen = choose_epochs(val_table({2: [0.3, 0.5, 0.4], 3: [0.6, 0.3, 0.55]}), SPLITS)
    got = {(r.arm, r.test_session): r.epoch for r in chosen.itertuples()}
    # U tested on 3 uses validation session 2, and the reverse; S uses the mean of both: 0.45, 0.40, 0.475
    assert got == {("U", 3): 10, ("U", 2): 5, ("S", 1): 20}


def test_tie_takes_the_smaller_epoch():
    chosen = choose_epochs(val_table({2: [0.3, 0.5, 0.5], 3: [0.4, 0.4, 0.4]}), SPLITS)
    assert chosen.set_index(["arm", "test_session"])["epoch"].to_dict() == {("U", 3): 10, ("U", 2): 5, ("S", 1): 10}


def full_results(score):
    rows = [dict(train_session=k.train_session, target=k.target, seed=k.seed, arm=r.arm, test_session=r.test_session,
                 **{m: score(k, r) for m in METRICS}) for k in iter_keys(SPLITS) for r in SPLITS.results[k.train_session]]
    return pd.DataFrame(rows)


def test_statistics_use_persons_not_runs():
    base = full_results(lambda k, r: 0.5 + 0.01 * k.target + 0.02 * r.test_session + 0.1 * (r.arm == "S"))
    better = full_results(lambda k, r: 0.5 + 0.01 * k.target + 0.02 * r.test_session + 0.1 * (r.arm == "S")
                          + 0.002 * k.target + 0.01 * (k.seed - 1))
    a, b = stats.per_subject(better), stats.per_subject(base)
    assert len(b.loc["U"]) == len(b.loc["S"]) == 15
    assert np.allclose(b.loc["U"]["macro_f1"], 0.54 + 0.01 * np.arange(1, 16)) and np.allclose(b.loc["S-U"], 0.1)
    row = stats.compare(a, b).set_index(["arm", "metric"]).loc[("U", "macro_f1")]
    assert row["n"] == row["better"] == 15 and np.isclose(row["diff"], 1.6) and row["lo"] < 1.6 < row["hi"]
    assert np.isclose(row["p"], 2 / 2**15)  # the smallest p that 15 persons can give
    assert stats.compare(a, a)["p"].eq(1).all()


def test_different_persons_are_rejected():
    a = stats.per_subject(full_results(lambda k, r: 0.5 + 0.01 * k.target))
    with pytest.raises(ValueError):
        stats.compare(a, a.drop(index=15, level="target"))


def test_scripts_from_run_log_to_comparison(tmp_path):
    """Invented counts for all 135 runs. "good" beats "bad"; the best epoch on validation is 10, on test it is 20."""
    def counts(correct):
        wrong = (100 - correct) // 3
        cm = np.full((4, 4), wrong) + np.eye(4, dtype=int) * (correct - wrong)
        return [correct * 24 // 100, 24, *cm.ravel().tolist()]

    for name, bonus in (("good", 9), ("bad", 0)):
        folder = tmp_path / name
        lock_config(folder, {"seeds": [0, 1, 2]})
        for k in iter_keys(SPLITS):
            val = [[s, p, e, *counts(c)] for s in {1, 2, 3} - {k.train_session} for p in SPLITS.subjects[k.target]["val"]
                   for e, c in ((5, 40), (10, 70), (20, 55))]
            test = [[s, k.target, e, *counts(c + bonus + k.target % 3 + 12 * (s == k.train_session))] for s in (1, 2, 3)
                    for e, c in ((5, 34), (10, 49), (20, 70))]
            append_run(folder, {"run": k.stem, "train_session": k.train_session, "target": k.target, "seed": k.seed,
                                "val": val, "test": test})
        evaluate(folder, with_test=True)
    assert {f.name for f in (tmp_path / "good").iterdir()} == {"config.yaml", "runs.jsonl", "summary_val.txt",
                                                               "summary_test.txt", "tables"}
    results = pd.read_csv(tmp_path / "good" / "tables" / "test_results.csv")
    assert (results["arm"] == "U").sum() == 270 and (results["arm"] == "S").sum() == 135
    assert set(results["epoch"]) == {10}  # chosen on validation, although epoch 20 is better on test
    assert len(pd.read_csv(tmp_path / "good" / "tables" / "test_per_subject.csv")) == 45  # 15 persons x (U, S, S-U)
    table = compare_folders("good", "bad", tmp_path).set_index(["arm", "metric"])
    assert table.loc[("U", "acc"), "n"] == 15 and 8 < table.loc[("U", "acc"), "diff"] < 10
    assert table.loc[("U", "acc"), "p"] < 0.001 and (tmp_path / "compare" / "good_vs_bad.csv").exists()


def test_cross_entropy_matches_sklearn():
    from sklearn.metrics import log_loss
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, 200)
    p = rng.dirichlet(np.ones(4), len(y))
    from src.evaluation.metrics import cross_entropy_sum
    total, n = cross_entropy_sum(y, p)
    assert n == 200 and np.isclose(total / n, log_loss(y, p, labels=range(4)))


def test_epoch_choice_by_loss_takes_the_lowest():
    val = val_table({2: [0.3, 0.5, 0.4], 3: [0.6, 0.3, 0.55]})
    val["loss"] = val["epoch"].map({5: 1.0, 10: 0.8, 20: 0.9}) + np.where(val["session"] == 3, val["epoch"] / 100, 0)
    chosen = choose_epochs(val, SPLITS, by="loss")
    # session 2: 1.0, 0.8, 0.9 -> 10; session 3: 1.05, 0.9, 1.1 -> 10; mean of both -> 10
    assert chosen.set_index(["arm", "test_session"])["epoch"].to_dict() == {("U", 3): 10, ("U", 2): 10, ("S", 1): 10}
    row = chosen.set_index(["arm", "test_session"]).loc[("U", 3)]
    assert np.isclose(row["val_loss"], 0.8) and np.isclose(row["val_macro_f1"], 0.5)
    by_f1 = choose_epochs(val, SPLITS)  # the default stays macro-F1
    assert by_f1.set_index(["arm", "test_session"])["epoch"].to_dict() == {("U", 3): 10, ("U", 2): 5, ("S", 1): 20}
    with pytest.raises(ValueError):
        choose_epochs(val.drop(columns="loss"), SPLITS, by="loss")
