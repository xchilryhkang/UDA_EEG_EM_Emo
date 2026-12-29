# CSMM on SEED-IV

Code for the paper "Multi-Modal Cross-Subject Emotion Feature Alignment and Recognition with EEG and Eye
Movements" (IEEE TAFFC 2025), modified to run on
packed SEED-IV features with fixed cross-subject, unseen-clip splits (`protocols/folds_v1.json`).

Origin: https://github.com/xbrainnet/CSMM, commit `ea99eed9c09709d6b4e4b6afcfd0e56d8316b7b5` by the paper's
authors. That repository has no licence file: all rights to the original code stay with its authors. This is not the
official version. All changes are listed in `DEVIATIONS.md`, and the first commit here holds the original code, so
`git diff` between the first commit and `main` shows them.

## Data

SEED-IV needs a signed BCMI agreement and is not included. Put `seed4_features.npz` and `seed4_meta.csv` in
`data/seed4/seed4/`, or pass their folder with `--data-dir`.

- `seed4_features.npz`: `X_eeg` (37575 x 310), `X_eye` (37575 x 31), `y`, `has_eye`; one row per 4-s window
- `seed4_meta.csv`: `row, subject, session, date, trial, win_idx, label, has_eye, source_file`

## Commands (Windows, from this folder)

```
.\run check                 leakage and correctness tests
.\run smoke                 tiny end-to-end run, 2 epochs; the numbers are meaningless
.\run train --jobs 4        main result: arm U, inductive, 405 runs
.\run test                  metrics from the saved predictions
```

`train` skips finished runs: repeat the same command to resume. More options:

```
.\run train --jobs 4 --seeds 0                                      one seed, 135 runs
.\run train --jobs 4 --arms U S --modes inductive transductive      everything, 2430 runs
.\run train --jobs 4 --pairing clip                                 ablation: pairs from the same clip
```

Elsewhere (Linux, Kaggle), call Python directly:

```
python main_modalFusion.py --data-dir <folder with seed4_features.npz> --jobs 4
python evaluate_seed4.py
```

To split work over machines, add `--shard 1/3`, `--shard 2/3`, ... and gather the `parts` folders.

## Output

Paths are for the full project; a stand-alone clone writes to its own `outputs/` and `results/`.

| Path | Content |
|---|---|
| `code/outputs/csmm_seed4/parts/` | predictions, one file per run |
| `code/outputs/csmm_seed4/predictions/` | the same, merged per method, arm and mode (written by `test`) |
| `code/outputs/csmm_seed4/models/` | trained weights |
| `code/results/csmm_seed4/` | `summary.csv`, `per_target.csv`, `per_run.csv`, `inflation.csv`, configuration, run log |

## Setup

```
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

`run.bat` uses `.venv` in this folder, or `code/.venv` inside the project.

## Files

`seed4_data.py` splits and normalisation; `main_SANN_IV.py` stage 1 (alignment across subjects);
`main_modalFusion.py` stage 2 (fusion) and the experiment loop; `evaluate_seed4.py` metrics; `configs/eeg_eye.yaml`
hyperparameters. Not used any more: `metric_IV.py`, `mydata_loader.py`, `utils.py`, `optim/`,
`main_SANN_IV_eye.py` (merged into `main_SANN_IV.py`), and the authors' `SEED_IV_result*` and `*_save_IV*` folders.
