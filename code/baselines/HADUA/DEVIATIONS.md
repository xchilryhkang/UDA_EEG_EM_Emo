# HADUA in this project

Source of the code: `UPSTREAM.md`. Protocol: `PROTOCOL.md`. Every change in the original files is marked `[fix]`.
The upstream `README.md` was removed on 2026-12-31; what is needed from it is in the next section, the full text is in git (`git show 0951f72:code/baselines/HADUA/README.md`).

## The method (from the upstream README, checked against the code)

Transductive UDA for EEG + eye: labelled source persons, one unlabelled target person. Loss = CE + 1.0 x MMD + 0.1 x CMMD.

| File | Content |
|---|---|
| `backbone.py` | MLP encoder per modality, 256-128-64 |
| `SDA_DDA_3.py` | the network: EEG self-attention, eye self-attention, EEG-to-eye cross-attention (3 x 128 = 384), classifier |
| `guessmatch.py` | Gaussian confidence weights and Uniform Alignment (the README calls it `softmatch2.py`) |
| `mmd.py`, `cmmd_5.py` | MMD; CMMD with confidence-weighted soft labels (its 0.1 is inside the function) |
| `main_.py`, `load_data2_multi_eye.py` | original SEED script and loader, not used here |
| `run_seed4.py`, `seed4_data.py` | ours: SEED-IV runs and data |

| Setting | Value |
|---|---|
| Training | Adam, batch 128, 200 epochs, last epoch; lr 5e-3 encoders, 5e-2 attention; weight decay 1e-3 |
| Network | embeddings 64, attention 128 with 16 heads, classifier hidden 32, dropout 0.5 (attention, classifier) |
| Confidence weights | EMA momentum 0.999, initial mean 1/C, initial variance 1.0, maximum weight 1.0, exponent 0.5 in CMMD |
| Uniform Alignment | temperature 1.0, strength 0.3 / (1 + exp((epoch - 20) / 6)) |
| Kernels (MMD, CMMD) | 5 Gaussian kernels, multiplier 2.0 |

Reported by the paper (LOSO, target subject seen unlabelled, window level; other split and preprocessing, never in our tables):

| | SEED | SEED-IV | SEED-V |
|---|---|---|---|
| Accuracy | 94.68 +- 3.91 | 92.00 +- 5.29 | 88.82 +- 10.76 |
| Macro-F1 | 94.69 +- 3.74 | 92.88 +- 4.64 | 90.68 +- 8.77 |
| Source-only accuracy | 87.34 +- 6.40 | 81.05 +- 10.16 | 83.51 +- 10.75 |

The authors chose these hyperparameters by target accuracy (stated in the paper).
Use: the README allows academic research only; there is no licence file.
Cite: J. Tang et al., "HADUA: Hierarchical Attention and Dynamic Uniform Alignment for Robust Cross-Subject Emotion Recognition", IEEE JBHI, 2026, doi 10.1109/JBHI.2026.3738383.

## Bugs fixed in the original code

| File | Bug | Effect | Fix |
|---|---|---|---|
| `main_.py` | `np.savetxt(...)` for the EMA statistics is called without the data | `TypeError` at the end of epoch 1: the script cannot finish | writes the collected statistics |
| `main_.py` | logs written to fixed `F:\Emotion_datasets\...` paths | fails on any other machine | written to the working folder |
| `main_.py` | precision and F1 use `average='weighted'` | the paper reports macro-F1 | `average='macro'` |
| `main_.py` | the target iterator is rebuilt right after the first draw of every epoch | one target batch per epoch is drawn from a different shuffle | removed (`n_batch = min(...)` never exhausts it) |
| `main_.py` | every batch is kept on the device in four unused lists | memory only | removed |
| `backbone.py`, `SDA_DDA_3.py` | eye encoder input fixed to 33 features | SEED-IV has 31 eye features | `CFE_eye(in_dim)`, `Transfer_Net(eye_in_dim=...)`; default 33 keeps the original behaviour |
| `main_.py` | `n_class = 3`, 12 subjects (SEED settings) | SEED-IV needs 4 classes, 15 persons | set in `run_seed4.py`; `main_.py` left as SEED |

Noted in the published code:
- **The classifier is never trained** in the published code: `model.classifier` is not in the Adam parameter groups, so the encoders and the attention adapt to a fixed random head. `run_seed4.py` trains it at 5e-3, the encoders' lr (`--classifier-lr 0` = as published). The attention's lr (5e-2) breaks training. Source cross-entropy at epoch 200 in 6 test runs each (target 1): 0.05-0.11 untrained, 0.03-0.22 at 5e-3, 1.35-1.38 (one run 168.6) at 5e-2, where every window got one class. Target scores were not looked at.
- The attention modules see a sequence of length 1, so the softmax is always 1: self-attention reduces to `W_o W_v x`, and the "EEG-guided cross-attention" is a linear map of the eye features only. Dropout (0.5) is applied to that attention weight of 1, so in training each head's output is zeroed or doubled at random.
- One epoch is `min(len(source), len(target))` batches: about 6 batches of 128 source windows (768 of ~23,400) per epoch, 1,200 steps in 200 epochs.
- `weigth_init`, `segmented_function*`, `confidence_threshold` (0) and `self.P` are unused.

## Data (`seed4_data.py`)

This project's packed SEED-IV features (`seed4_features.npz`, `seed4_meta.csv`): EEG de_LDS 310, eye 31, log transform of eye columns 19, 21, 26, 29, z-score per (person, day) on its own windows (eye statistics on windows with eye), missing eye values set to 0 (HADUA has no mask). Same as `code/src/dataloader`.

## Without alignment (`--no-align`)

The MMD and CMMD losses are 0, all else is equal. The target still passes through the network in training, so BatchNorm sees it, and the per-person z-score stays: this is "no alignment loss", not "no adaptation".

## Kaggle

1. Upload `seed4_features.npz` and `seed4_meta.csv` as a **private** Kaggle dataset (SEED-IV licence) and attach it to the notebook; `run_seed4.py` finds it under `/kaggle/input`.
2. Turn GPU and Internet on. One notebook per version (225 runs, about 3 hours), same GPU type for all.
3. Paste one cell, then Save Version > Save & Run All. The code comes from GitHub, so push first.

HADUA, main table, output `/kaggle/working/hadua/`:

```
!rm -rf /kaggle/temp/repo && git clone -q --depth 1 https://github.com/xchilryhkang/UDA_EEG_EM_Emo.git /kaggle/temp/repo
!python -u /kaggle/temp/repo/code/baselines/HADUA/run_seed4.py --save-model --pack
```

Without the alignment losses, output `/kaggle/working/hadua_noalign/`:

```
!rm -rf /kaggle/temp/repo && git clone -q --depth 1 https://github.com/xchilryhkang/UDA_EEG_EM_Emo.git /kaggle/temp/repo
!python -u /kaggle/temp/repo/code/baselines/HADUA/run_seed4.py --save-model --pack --no-align
```

Classifier check, seed 0, 2 x 45 runs (about 1 h 15 min): trained (the first 45 runs of the main table) and untrained as published (`/kaggle/working/hadua_clf0/`); plan in `logs/decisions.md`, 2026-12-31:

```
!rm -rf /kaggle/temp/repo && git clone -q --depth 1 https://github.com/xchilryhkang/UDA_EEG_EM_Emo.git /kaggle/temp/repo
!python -u /kaggle/temp/repo/code/baselines/HADUA/run_seed4.py --save-model --pack --seeds 0
!python -u /kaggle/temp/repo/code/baselines/HADUA/run_seed4.py --save-model --pack --seeds 0 --classifier-lr 0 --out /kaggle/working/hadua_clf0
```

A notebook can end as successful even if a `!python` line failed: check that the log ends with the summary.

Each output folder holds `summary.txt`, `per_person.csv`, `per_run.csv`, `runs.jsonl`, `preds.zip` (window logits every 10 epochs) and `models.zip` (final weights, `k<target>_j<day>_seed<seed>.pt`). The two zips are made at the end; if a session stops early, copy the folder back to the same place and run again: finished runs are skipped.
