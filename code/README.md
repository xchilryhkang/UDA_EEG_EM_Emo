# Code layout (draft)

Cross-subject EEG + eye-movement (EM) emotion recognition on SEED-IV.
Setting: **UDA** (tentative, 2026-12-25). Training may have two stages, source
first and then target. Open question: does stage 2 still use source data? If not, the method is source-free.
All runs follow `protocols/protocol_v2.md` and `protocols/splits_v2.json` (2026-12-25). Version 1 is in `protocols/archive/`.

Status: in `src/dataloader/`, `base.py`, `seed4.py` and `loader.py` are valid for v2. `splits.py` and `normalize.py` **still
follow v1** and must be rewritten before any run. The rest is planned;
a file is created only when it has real code.

```
code/
├── protocols/             # protocol v2 and its splits, do not edit; archive/ holds v1
├── baselines/CSMM/        # baseline, separate git repo, runs on its own
├── src/                   # our method
│   ├── models/            # one file per part, named by its task
│   │   ├── eeg_enc.py     # EEG encoder (310 features)
│   │   ├── em_enc.py      # EM encoder (31 features)
│   │   ├── fusion.py      # joins EEG and EM
│   │   ├── cls.py         # emotion classifier (4 classes)
│   │   ├── <module>.py    # any extra module
│   │   └── model.py       # builds the full model from the parts
│   ├── losses/            # one file per loss: tensors in, loss out
│   ├── dataloader/
│   │   ├── base.py        # EmotionData, the structure every dataset returns
│   │   ├── seed4.py       # SEED-IV: reads the files, fixed transform
│   │   ├── splits.py      # run key, the four sets of the protocol
│   │   ├── normalize.py   # z-score per person
│   │   └── loader.py      # batches, one loader per set
│   ├── evaluation/        # works on saved predictions only
│   │   ├── metrics.py     # macro-F1, accuracy, balanced accuracy, clip vote
│   │   ├── stats.py       # bootstrap, Wilcoxon, inflation, adapt_gain
│   │   └── probe.py       # clip probe
│   └── utils/
│       ├── seed.py        # random seed
│       ├── checkpoint.py  # save and load models
│       └── io.py          # config, predictions, run metadata
├── trainer/
│   ├── train.py           # training loops (stages); learning strategy lives here
│   ├── val.py             # source validation subjects only
│   ├── test.py            # predicts and saves, computes no score
│   └── runner.py          # loops over session, target, fold, seed; resumes
├── scripts/               # files to run
├── configs/               # one yaml per experiment
├── tests/                 # leakage checks (protocol v2 section 6)
├── data/                  # SEED-IV, never committed
├── outputs/<exp>/         # models, predictions, never committed
└── results/<exp>/         # small result tables
```

## Rules

1. Run every command from `code/`, so that `src` and `trainer` can both be imported.
2. `src/` never imports from `baselines/`. A test checks that both give the same splits.
3. Target labels never enter `trainer/`. They are used only in `src/evaluation/`.
4. The epoch is chosen from a fixed grid on the two validation subjects only (protocol v2, section 4). No early stopping.
5. Predictions use the format of protocol v2 section 5, so one evaluator scores our method and the baselines.
6. `utils/` holds only code unrelated to the task. A helper used by one file stays in that file.
7. Source-only is the same model trained without target data. It is the reference for `adapt_gain`.

## Adding a dataset

Write `src/dataloader/<name>.py` that returns `EmotionData`, a fold file in `protocols/`, and a config. Other files must not
hard-code numbers of one dataset (feature sizes, classes, subjects, clips).

## Order of work

1. `src/dataloader/` and `tests/`
2. `src/evaluation/`, tried on the saved CSMM predictions
3. `src/models/`, `src/utils/`, `trainer/` with source-only, then a small trial run
4. The proposed UDA method

## Note

Baselines live in `baselines/`, because `src/` is reserved for our method.
