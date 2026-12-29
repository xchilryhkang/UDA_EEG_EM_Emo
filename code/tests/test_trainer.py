"""The training code from end to end, with the linear trial model on a few runs (check 7 of protocol v2 section 6)."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.evaluate import evaluate
from src.dataloader.splits import RunKey, build_sets, load_splits
from src.evaluation.metrics import score_table, scores
from src.evaluation.select_epoch import choose_epochs
from src.models import build_model
from src.utils.io import append_run, read_runs
from src.utils.random_seed import set_seed
from trainer import runner
from trainer.predict import predict, to_device
from trainer.runner import run_all, run_once
from trainer.train_loop import train

SPLITS = load_splits()
KEY = RunKey(1, 15, 0)
CONFIG = {"model": "linear", "train": {"lr": 1e-3, "weight_decay": 1e-2, "batch_size": 256, "epochs": 3},
          "seeds": [0]}
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_same_key_same_result_and_other_seed_differs(normalized, device):
    a, b, c = (run_once(normalized, SPLITS, k, CONFIG, device) for k in (KEY, KEY, RunKey(1, 15, 1)))
    assert a["val"] == b["val"] and a["test"] == b["test"] and a["val"] != c["val"]
    assert len(a["val"]) == 2 * 2 * 3 and len(a["test"]) == 3 * 3  # (sessions x persons) x epochs


def test_labels_of_val_and_test_do_not_reach_training(normalized, monkeypatch):
    """Change these labels: the probabilities of every epoch must stay the same, only the scores change."""
    sets = build_sets(normalized, SPLITS, KEY)
    y = normalized.y.copy()
    held_out = np.concatenate([s.row for role in ("val", "test") for s in sets[role].values()])
    y[held_out] = (y[held_out] + 1) % 4
    outputs = []

    def recorded(*args, **kwargs):
        outputs.append(train(*args, **kwargs))
        return outputs[-1]

    monkeypatch.setattr(runner, "train", recorded)
    a, b = (run_once(data, SPLITS, KEY, CONFIG, "cpu") for data in (normalized, replace(normalized, y=y)))
    (p, _), (q, _) = outputs
    assert set(p) == {1, 2, 3} and a["val"] != b["val"] and a["test"] != b["test"]
    assert all(np.array_equal(p[e][s], q[e][s]) for e in p for s in p[e])


def test_choice_ignores_test_scores(normalized):
    record = run_once(normalized, SPLITS, KEY, CONFIG, "cpu")
    changed = {**record, "test": [[*row[:3], 0, 24, *([5] * 16)] for row in record["test"]]}
    a, b = (choose_epochs(score_table({"r": r}, "val"), SPLITS) for r in (record, changed))
    pd.testing.assert_frame_equal(a, b)


def test_resume_save_and_locked_config(tmp_path, capsys):
    folder = tmp_path / "trial"
    run = lambda config, targets, save=(): run_all(config, folder, "cpu", train_sessions=[1], targets=targets, save=save)
    run(CONFIG, [15])
    assert not (folder / "runs").exists()  # only small files by default
    first = read_runs(folder)[KEY.stem]
    run(CONFIG, [15, 1])
    assert "2 runs, 1 already done" in capsys.readouterr().out and len(read_runs(folder)) == 2

    # switching the files on repeats the runs, with the same result
    run(CONFIG, [15], ["predictions", "weights"])
    assert "WARNING" not in capsys.readouterr().out and read_runs(folder)[KEY.stem]["test"] == first["test"]
    out = folder / "runs" / KEY.stem
    p = pd.read_parquet(out / "predictions.parquet")
    chosen = choose_epochs(score_table({"r": first}, "val"), SPLITS)["epoch"].tolist()
    assert set(p.epoch) == set(chosen) and len(p) == len(set(chosen)) * (1664 + 1644 + 851 + 832 + 822)
    one = p[(p.role == "test") & (p.eval_session == 3) & (p.epoch == chosen[0])]
    row = next(r for r in first["test"] if r[:3] == [3, 15, chosen[0]])
    assert np.isclose((one[["p0", "p1", "p2", "p3"]].to_numpy().argmax(1) == one.label).mean(), scores([row[3:]])["acc"][0])
    assert set(torch.load(out / "weights.pt")) == set(chosen)

    with pytest.raises(SystemExit):
        run({**CONFIG, "model_args": {"n_classes": 5}}, [15])


def test_a_cut_line_is_not_a_finished_run(tmp_path):
    append_run(tmp_path, {"run": "a"})
    with open(tmp_path / "runs.jsonl", "a") as f:
        f.write(json.dumps({"run": "b", "val": [1, 2]})[:-5])
    append_run(tmp_path, {"run": "c"})
    assert set(read_runs(tmp_path)) == {"a", "c"}


def test_test_scores_stay_closed(tmp_path):
    folder = tmp_path / "trial"
    run_all(CONFIG, folder, "cpu", train_sessions=[1], targets=[15])
    evaluate(folder)
    assert {f.name for f in folder.iterdir()} == {"config.yaml", "runs.jsonl", "summary_val.txt", "tables"}
    assert {f.name for f in (folder / "tables").iterdir()} == {"chosen_epochs.csv", "val_by_epoch.csv"}
    with pytest.raises(SystemExit):  # not all runs are there
        evaluate(folder, with_test=True)


def test_seed_sets_initial_weights():
    def weights(seed):
        set_seed(seed)
        return build_model(CONFIG).head.weight.detach().clone()
    assert torch.equal(weights(0), weights(0)) and not torch.equal(weights(0), weights(1))


def test_prediction_keeps_row_order(normalized):
    s = build_sets(normalized, SPLITS, KEY)["test"][3]
    model = build_model(CONFIG)
    batch = to_device({"X_eeg": torch.from_numpy(s.X_eeg), "X_eye": torch.from_numpy(s.X_eye)}, "cpu")
    assert np.allclose(predict(model, s, "cpu"), model(batch).softmax(1).detach().numpy(), atol=1e-6)


def test_run_stores_the_loss_of_every_count_row(normalized):
    from src.evaluation.metrics import cross_entropy_sum
    record = run_once(normalized, SPLITS, KEY, CONFIG, "cpu")
    for role in ("val", "test"):
        assert [r[:3] for r in record[f"{role}_loss"]] == [r[:3] for r in record[role]]
        table = score_table({"r": record}, role)
        assert "loss" in table and (table["loss"] > 0).all() and np.isfinite(table["loss"]).all()
    # the stored loss is the cross-entropy of the predicted probabilities
    sets = build_sets(normalized, SPLITS, KEY)
    set_seed(KEY.seed)
    p, _ = train(build_model(CONFIG), sets, CONFIG["train"], KEY.seed, "cpu")
    s = sets["test"][3]
    total, n = cross_entropy_sum(normalized.y[s.row], p[3][("test", 3)])
    row = next(r for r in record["test_loss"] if r[:3] == [3, 15, 3])
    assert np.isclose(row[3], total) and row[4] == n
