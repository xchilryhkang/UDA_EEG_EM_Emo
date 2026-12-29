"""All runs of one configuration: skips finished runs, so the same command resumes an interrupted experiment."""
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4
from src.dataloader.splits import build_sets, iter_keys, load_splits
from src.evaluation.metrics import count, cross_entropy_sum, score_table
from src.evaluation.select_epoch import choose_epochs
from src.models import build_model
from src.utils.io import append_run, code_version, lock_config, read_runs
from src.utils.random_seed import set_seed
from trainer.logistic import fit_logistic
from trainer.train_loop import train

SAVED = {"predictions": "predictions.parquet", "weights": "weights.pt"}
_data = None


def prediction_table(data_set, labels, proba, **constants):
    table = pd.DataFrame({"eval_subject": data_set.subject, "row": data_set.row, "trial": data_set.trial,
                          "label": labels[data_set.row]}).assign(**constants)
    table[[f"p{c}" for c in range(proba.shape[1])]] = proba
    return table


def run_once(data, splits, key, config, device, folder=None, save=()):
    """One training run. Labels of validation and test subjects are used after training, for the counts only.

    Returns the record for runs.jsonl: rows of [session, person, epoch, *count] for val and test.
    save: any of SAVED, written to folder/runs/<run>/.
    """
    start = time.time()
    sets = build_sets(data, splits, key)
    set_seed(key.seed)
    if config["model"] == "logistic":
        probabilities, weights = fit_logistic(sets, **config["model_args"])
    else:
        probabilities, weights = train(build_model(config), sets, config["train"], key.seed, device,
                                       keep_weights="weights" in save)
    record = {"run": key.stem, **asdict(key), "val": [], "test": [], "val_loss": [], "test_loss": []}
    for epoch, by_set in probabilities.items():
        for (role, session), proba in by_set.items():
            s = sets[role][session]
            for person in np.unique(s.subject):
                own = s.subject == person
                y = data.y[s.row[own]]
                record[role].append([session, int(person), epoch, *count(y, proba[own], s.trial[own])])
                record[f"{role}_loss"].append([session, int(person), epoch, *cross_entropy_sum(y, proba[own])])
    if save:  # only the epochs chosen on the validation subjects: at most three per run
        out = folder / "runs" / key.stem
        out.mkdir(parents=True, exist_ok=True)
        chosen = sorted(set(choose_epochs(score_table({key.stem: record}, "val"), splits)["epoch"]))
        if "predictions" in save:
            tables = [prediction_table(sets[role][session], data.y, proba, role=role, eval_session=session, epoch=epoch)
                      for epoch in chosen for (role, session), proba in probabilities[epoch].items()]
            pd.concat(tables, ignore_index=True).assign(**asdict(key)).to_parquet(out / SAVED["predictions"], index=False)
        if "weights" in save:
            torch.save({epoch: weights[epoch] for epoch in chosen}, out / SAVED["weights"])
    record["seconds"] = round(time.time() - start, 1)
    return record


def _worker_run(key, config, device, folder, save):
    global _data
    if device == "cpu":
        torch.set_num_threads(2)  # small models gain nothing from more, and several jobs share the CPU
    if _data is None:  # once per process
        _data = normalize(load_seed4()), load_splits()
    return run_once(*_data, key, config, device, folder, save)


def run_all(config, folder, device, jobs=1, train_sessions=None, targets=None, save=()):
    lock_config(folder, config)
    finished = read_runs(folder)
    keys = list(iter_keys(load_splits(), train_sessions, targets, config["seeds"]))
    todo = [k for k in keys if k.stem not in finished or "val_loss" not in finished[k.stem]  # runs before the loss
            or not all((folder / "runs" / k.stem / SAVED[name]).exists() for name in save)]
    print(f"{folder.name}: {len(keys)} runs, {len(keys) - len(todo)} already done, {device}, {jobs} job(s)", flush=True)
    version = {**code_version(), "device": torch.cuda.get_device_name() if device == "cuda" else device}
    if others := {r["device"] for r in finished.values()} - {version["device"]}:
        raise SystemExit(f"earlier runs used {others}: rounding differs between devices, so do not mix them")

    def finish(n, record):
        old = finished.get(record["run"])
        if old and (old["val"], old["test"]) != (record["val"], record["test"]):
            print(f"  WARNING: {record['run']} differs from its earlier run", flush=True)
        append_run(folder, {**record, **version})  # only this process writes
        print(f"[{n}/{len(todo)}] {record['run']}  {record['seconds']:.0f}s", flush=True)

    if jobs == 1:
        for n, key in enumerate(todo, 1):
            finish(n, _worker_run(key, config, device, folder, save))
    else:
        with ProcessPoolExecutor(jobs) as pool:
            futures = [pool.submit(_worker_run, key, config, device, folder, save) for key in todo]
            for n, future in enumerate(as_completed(futures), 1):
                finish(n, future.result())
