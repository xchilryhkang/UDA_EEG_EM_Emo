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

Noted, not changed (kept as published):
- **The classifier is never trained** (as published; since protocol v3, 2026-12-31, `run_seed4.py` trains it at 5e-3 by default, `--classifier-lr 0` is the published version): `model.classifier` is not in the Adam parameter groups, so it keeps its random initialisation and the encoders and attention adapt to a fixed random head. Kept as published, because adding it at the attention lr (5e-2) breaks training: checked on target 1, 6 U runs, source cross-entropy at epoch 200 was 0.05-0.11 untrained, 0.03-0.22 at 5e-3, and 1.35-1.38 (one run 168.6) at 5e-2, where every target window got one class. Judged on the source loss only, target scores not looked at.
- The attention modules see a sequence of length 1, so the softmax is always 1: self-attention reduces to `W_o W_v x`, and the "EEG-guided cross-attention" is a linear map of the eye features only. Dropout (0.5) is applied to that attention weight of 1, so in training each head's output is zeroed or doubled at random.
- One epoch is `min(len(source), len(target))` batches: about 6 batches of 128 source windows (768 of ~11,700) per epoch, 1,200 steps in 200 epochs.
- `weigth_init`, `segmented_function*`, `confidence_threshold` (0) and `self.P` are unused.

## Data (`seed4_data.py`)

This project's packed SEED-IV features (`seed4_features.npz`, `seed4_meta.csv`): EEG de_LDS 310, eye 31, log transform of eye columns 19, 21, 26, 29, z-score per (person, session) on its own windows (eye statistics on windows with eye), missing eye values set to 0 (HADUA has no mask). Same as `code/src/dataloader`.

## Protocol until 2026-12-30 (`run_seed4.py` at commit 967c315)

Replaced by protocol v3, see `PROTOCOL.md`. This section and the next describe the 2 x 405 runs in `models/`; their scores must not share a table with v3 runs.

- Source: the 14 other persons on day `i`, labelled. Target: person `k` on day `j`, all its windows, unlabelled during training (transductive, as in the paper; target labels are passed to nothing but the final scoring and the logged curve).
- Fixed 200 epochs, final epoch scored, no validation and no selection. The paper's reference configuration: Adam, batch 128, lr 5e-3 (encoders) / 5e-2 (attention), no lr given for the classifier, weight decay 1e-3, 16 heads, hidden 128.
- Arm **U**: `j != i` (6 day pairs), the main result. Arm **S**: `j = i` (3), the target watched the same 24 clips as the source.
- Seeds 0, 1, 2: 15 x 9 x 3 = 405 runs (270 U, 135 S).
- Scores per run: accuracy, macro-F1, macro OvR AUC, per-class F1, confusion matrix, clip-vote accuracy. Summary: mean per person over day pairs and seeds, then over 15 persons with a 95% bootstrap over persons.

## Clip-shortcut outputs

1. **S - U** per person (accuracy, macro-F1, AUC, clip vote), bootstrap interval and Wilcoxon: a large gap means the score rests on having seen the same clips.
2. **Clip retrieval** at the final epoch: each target clip mean is matched (cosine, centred) to the 24 source clip prototypes (mean over the 14 source persons), on HADUA's fused features and on the raw input:
   - `ret_*_emotion`: the nearest prototype has the target clip's emotion (chance 25), both arms;
   - arm S only, `ret_*_clip`: it is the target's own clip (chance 4.2); `ret_*_clip_within`: own clip among the 6 prototypes of the same emotion (chance 16.7), i.e. clip identity beyond emotion. Fused above input means the network sharpened clip identity.
3. `clip_consistency`: share of a clip's windows that get the clip's majority label.
4. Per run: target scores and losses every 10 epochs (`curve`, logged only), EMA confidence and class distribution, per-window probabilities in `preds/`.

## Without alignment (`--no-align`)

The MMD and CMMD losses are replaced by 0. Everything else is the same: data, steps, random draws, and the target still passes through the network in training, so BatchNorm sees it. The difference between the two versions is therefore the effect of the two alignment losses only. The per-person z-score stays in both.

## Kaggle (protocol v3)

1. Upload `seed4_features.npz` and `seed4_meta.csv` as a **private** Kaggle dataset (SEED-IV licence) and attach it to the notebook; `run_seed4.py` finds it under `/kaggle/input`.
2. Turn GPU and Internet on. One notebook per version (225 runs, about 3 hours), same GPU type for all.
3. Paste one cell, then Save Version > Save & Run All. The code comes from GitHub, so push first.

HADUA, main table, output `/kaggle/working/hadua_v3/`:

```
!rm -rf /kaggle/temp/repo && git clone -q --depth 1 https://github.com/xchilryhkang/UDA_EEG_EM_Emo.git /kaggle/temp/repo
!python -u /kaggle/temp/repo/code/baselines/HADUA/run_seed4.py --save-model --pack
```

Without the alignment losses, output `/kaggle/working/hadua_v3_noalign/`:

```
!rm -rf /kaggle/temp/repo && git clone -q --depth 1 https://github.com/xchilryhkang/UDA_EEG_EM_Emo.git /kaggle/temp/repo
!python -u /kaggle/temp/repo/code/baselines/HADUA/run_seed4.py --save-model --pack --no-align
```

Classifier check, seed 0, 2 x 45 runs (about 1 h 15 min): trained (the first 45 runs of the main table) and untrained as published (`/kaggle/working/hadua_v3_clf0/`); plan in `logs/decisions.md`, 2026-12-31:

```
!rm -rf /kaggle/temp/repo && git clone -q --depth 1 https://github.com/xchilryhkang/UDA_EEG_EM_Emo.git /kaggle/temp/repo
!python -u /kaggle/temp/repo/code/baselines/HADUA/run_seed4.py --save-model --pack --seeds 0
!python -u /kaggle/temp/repo/code/baselines/HADUA/run_seed4.py --save-model --pack --seeds 0 --classifier-lr 0 --out /kaggle/working/hadua_v3_clf0
```

A notebook can end as successful even if a `!python` line failed: check that the log ends with the summary.

Each output folder holds `summary.txt`, `per_person.csv`, `per_run.csv`, `runs.jsonl`, `preds.zip` (window logits every 10 epochs) and `models.zip` (final weights, `k<target>_j<day>_seed<seed>.pt`). The two zips are made at the end; if a session stops early, copy the folder back to the same place and run again: finished runs are skipped.
