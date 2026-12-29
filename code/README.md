# EEG + eye movement emotion recognition, cross-subject

Dataset: SEED-IV. Question: does a model work for a **new person** on **clips nobody in training has seen**?
The rules of every experiment are in `protocols/protocol_v2.md`, the exact subjects and sessions in `protocols/splits_v2.json`.
Version 1 is in `protocols/archive/`.

**Status (2026-12-26).** Written and tested: data, training loop, scores, statistics, scripts, logistic regression, three EEG
encoders, the EM encoder and the fusion. Not written: `losses/` and stage 2. A file is created only when it has real code.

**Open question.** Training may have two stages, source first and then target. If stage 2 does not use source data, the method
is source-free; if it does, it is two-stage UDA.

## Quick start

Run everything from `code/`, with the Python of `code/.venv` (`.venv\Scripts\python.exe`, written `python` below).

```
python -m pytest tests                                           # 1. checks, after every change in the code
python -m scripts.train --config configs/<name>.yaml --jobs 4    # 2. 135 runs; the same command resumes
python -m scripts.evaluate <name>                                # 3. validation scores -> summary_val.txt
python -m scripts.evaluate <name> --test                         # 4. test scores, only after the design is fixed
python -m scripts.compare <new> <old>                            # 5. is the difference significant?
```

## Folders

```
code/
├── protocols/             # protocol v2 and its splits, do not edit; archive/ holds v1
├── baselines/CSMM/        # baseline (xbrainnet/CSMM), kept in this repo, origin in UPSTREAM.md, runs on its own
├── baselines/HADUA/       # baseline (XuanSuTrum/HADUA), kept in this repo, origin in UPSTREAM.md
├── src/                   # our method
│   ├── models/            # one file per part, named by its task
│   │   ├── __init__.py    # model name in the yaml -> class
│   │   ├── linear.py      # trial model, only to try the code
│   │   ├── eeg_enc.py     # three EEG encoders: MLP, spatial filter, attention
│   │   ├── em_enc.py      # EM encoder (31 features)
│   │   ├── fusion.py      # joins EEG and EM
│   │   ├── cls.py         # emotion classifier (4 classes)
│   │   ├── <module>.py    # any extra module
│   │   └── model.py       # builds the full model from the parts
│   ├── losses/            # one file per loss: tensors in, loss out
│   ├── dataloader/
│   │   ├── base.py        # EmotionData, the structure every dataset returns
│   │   ├── seed4.py       # SEED-IV: reads the files, fixed transform
│   │   ├── splits.py      # run key, the train, val and test sets of a run
│   │   ├── normalize.py   # z-score per person and session, once for all runs
│   │   └── loader.py      # batches, one loader per set
│   ├── evaluation/        # scores and statistics
│   │   ├── metrics.py     # macro-F1, accuracy, balanced accuracy, clip vote
│   │   ├── stats.py       # per person, bootstrap, Wilcoxon, inflation
│   │   └── select_epoch.py # choice of the epoch, sees validation scores only
│   └── utils/
│       ├── random_seed.py # fixes all randomness of a run
│       └── io.py          # config, run log, run metadata
├── trainer/
│   ├── train_loop.py      # training loops (stages); learning strategy lives here
│   ├── logistic.py        # logistic regression, the reference
│   ├── predict.py         # probabilities of a validation or test set, no score
│   └── runner.py          # loops over training session, target, seed; resumes
├── scripts/               # files to run
├── configs/               # one yaml per experiment
├── tests/                 # leakage checks (protocol v2 section 6)
├── data/                  # SEED-IV, never committed
└── outputs/<config>/      # everything one configuration produces
    ├── summary_val.txt    # READ THIS: validation scores
    ├── summary_test.txt   # READ THIS: test scores, only after `evaluate --test`
    ├── config.yaml        # the configuration that was used
    ├── runs.jsonl         # raw counts of every run, for the scripts
    ├── tables/            # csv files behind the two summaries
    └── runs/<run>/        # only with --save: predictions.parquet, weights.pt; never committed
```

## Flow 1: from the files to a batch

```
data/seed4 -> seed4.py -> normalize.py -> splits.py -> loader.py -> model
              read        z-score         choose       batches of
              + log       once for all    the sets     tensors
```

| Step | Input -> output |
|---|---|
| `load_seed4()` | files -> `EmotionData`: 37,575 windows, EEG 310 and EM 31 features, raw, missing EM as NaN. Eye columns 19, 21, 26, 29 are log-transformed |
| `normalize(data)` | z-score with the statistics of the same person and session, no labels. The missing EM cells (NaN) become 0; `eye_mask` marks these 26 windows |
| `build_sets(data, splits, key)` | the sets of one run, see below. **Only the training set has labels** |
| `make_loader(set, ...)` | dicts of tensors: `X_eeg, X_eye, eye_mask, subject, session, trial, row`, and `y` for training |

One run is a `RunKey(train_session, target, seed)`. Example: training session 1, target 15.

| Set | Persons | Session | Use |
|---|---|---|---|
| `sets["train"]` | 1-12 | 1 | training, with labels |
| `sets["val"][2]`, `sets["val"][3]` | 13, 14 | 2, 3 | choice of the epoch |
| `sets["test"][2]`, `sets["test"][3]` | 15 | 2, 3 | test, arm U |
| `sets["test"][1]` | 15 | 1 | test, arm S; also the unlabelled target data for adaptation |

## Flow 2: training one configuration

```
scripts/train.py -> trainer/runner.py: for each of the 135 runs (3 training sessions x 15 targets x 3 seeds)
    build_sets          the sets of this run
    set_seed            before the model is created
    build_model         from the yaml file
    train_loop.train    trains for all epochs
        after every epoch: predict.py gives probabilities for val and test
    metrics.count       after training: confusion matrix per person, session and epoch
    append_run          one line in runs.jsonl; only now the run counts as finished
```

`train_loop.py` never receives a label of a validation or test person, and it never chooses an epoch.

## Flow 3: from the runs to a conclusion

One training run gives three results, because the model does not depend on the evaluation session:

| Arm | Train | Choose the epoch on | Test on | Meaning |
|---|---|---|---|---|
| **U** | 1 | 2 | 3 | clips unseen in training: the main result |
| **U** | 1 | 3 | 2 | same |
| S | 1 | mean of 2 and 3 | 1 | clips seen in training: measures how much is memorised |

So one configuration has 270 U results and 135 S results.

1. **Epoch** (`select_epoch.py`): highest macro-F1, averaged over the 2 validation persons. It reads validation scores only.
2. **Per person** (`stats.py`): the 18 U results of a person (6 session orders x 3 seeds) become one number.
3. **Statistics**: mean, standard deviation and 95% bootstrap interval over the **15 persons**. `S - U` is the inflation.
4. **Comparison** (`scripts/compare.py`): paired difference per person, Wilcoxon test and interval, n = 15.

Never test on the 270 results directly: the results of one person are not independent, so the p-value would be too small.
Validation scores are for choosing; intervals and tests are computed on the test persons only.

## Outputs

By default a run stores only counts (about 7 MB per configuration). They are enough for every score and test above.

| `--save` | Adds per run | Needed for | Size for 135 runs |
|---|---|---|---|
| `predictions` | probabilities of every window, at the chosen epochs | error analysis, confidence, combining models | about 60 MB |
| `weights` | the model at the chosen epochs (at most 3 per run) | feature plots, stage 2, reuse | about 100 MB for 64,000 parameters |

Use `--save predictions weights` for the final configurations. Finished runs without the files are repeated, and a warning
appears if a repeated run gives another result.

## How to change something

**A new model.** Write `src/models/<file>.py` with a class whose `forward(batch)` returns logits `(N, 4)`, add it to `MODELS` in
`src/models/__init__.py`, then write a config:

```yaml
model: linear          # name in MODELS
model_args: {}         # arguments of the class
train:
  lr: 1.0e-3
  weight_decay: 1.0e-2
  batch_size: 256
  epochs: 100          # validation is scored after every epoch
seeds: [0, 1, 2]
```

**A new loss or a second stage.** The formula goes in `src/losses/`, its use in `trainer/train_loop.py`.

**A switch.** If it can change a score (a module, a loss weight, the modalities), it goes in the yaml file, and every variant is a
new file. If it cannot (`--jobs`, `--save`), it is a command line option. CPU and GPU round differently, so all runs of one
configuration must use the same `--device`.

**Config names** say what is different, for example `eeg3_attention_em.yaml` or `em_only.yaml`: the name is also the output folder.
A changed config under an old name is refused.

**A new dataset.** Write `src/dataloader/<name>.py` that returns `EmotionData`, and a split file in `protocols/`. `runner.py` loads
SEED-IV directly and must then learn to choose the dataset. No other file may hard-code numbers of one dataset.

## Rules

1. Do not open the test scores while a design is still being chosen.
2. `src/` is reserved for our method and never imports from `baselines/`.
3. `utils/` holds only code unrelated to the task. A helper used by one file stays in that file.
4. SEED-IV data, checkpoints and predictions are never committed.
5. Decisions and dead ends go in `../logs/decisions.md`.
