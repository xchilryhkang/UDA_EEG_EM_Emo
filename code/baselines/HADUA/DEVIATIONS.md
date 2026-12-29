# HADUA in this project: fixes and protocol

Upstream: see `UPSTREAM.md`. Every change in the original files is marked `[fix]`.

## Bugs fixed in the original code

| File | Bug | Effect | Fix |
|---|---|---|---|
| `main_.py` | `np.savetxt(...)` for the EMA statistics is called without the data | `TypeError` at the end of epoch 1: the script cannot finish | writes the collected statistics |
| `main_.py` | logs written to fixed `F:\Emotion_datasets\...` paths | fails on any other machine | written to the working folder |
| `main_.py` | precision and F1 use `average='weighted'` | the paper and README report macro-F1 | `average='macro'` |
| `main_.py` | the target iterator is rebuilt right after the first draw of every epoch | one target batch per epoch is drawn from a different shuffle | removed (`n_batch = min(...)` never exhausts it) |
| `main_.py` | every batch is kept on the device in four unused lists | memory only | removed |
| `backbone.py`, `SDA_DDA_3.py` | eye encoder input fixed to 33 features | SEED-IV has 31 eye features | `CFE_eye(in_dim)`, `Transfer_Net(eye_in_dim=...)`; default 33 keeps the original behaviour |
| `main_.py` | `n_class = 3`, 12 subjects (SEED settings) | SEED-IV needs 4 classes, 15 persons | set in `run_seed4.py`; `main_.py` left as SEED |

Noted, not changed (kept as published):
- **The classifier is never trained**: `model.classifier` is not in the Adam parameter groups, so it keeps its random initialisation and the encoders and attention adapt to a fixed random head. Kept as published, because adding it at the attention lr (5e-2) breaks training: checked on target 1, 6 U runs, source cross-entropy at epoch 200 was 0.05-0.11 untrained, 0.03-0.22 at 5e-3, and 1.35-1.38 (one run 168.6) at 5e-2, where every target window got one class. Judged on the source loss only, target scores not looked at. `run_seed4.py --classifier-lr 0.1` trains it at 5e-3 (default 0, as published).
- The attention modules see a sequence of length 1, so the softmax is always 1: self-attention reduces to `W_o W_v x`, and the "EEG-guided cross-attention" is a linear map of the eye features only. Dropout (0.5) is applied to that attention weight of 1, so in training each head's output is zeroed or doubled at random.
- One epoch is `min(len(source), len(target))` batches: about 6 batches of 128 source windows (768 of ~11,700) per epoch, 1,200 steps in 200 epochs.
- `weigth_init`, `segmented_function*`, `confidence_threshold` (0) and `self.P` are unused.

## Data (`seed4_data.py`)

This project's packed SEED-IV features (`seed4_features.npz`, `seed4_meta.csv`): EEG de_LDS 310, eye 31, log transform of eye columns 19, 21, 26, 29, z-score per (person, session) on its own windows (eye statistics on windows with eye), missing eye values set to 0 (HADUA has no mask). Same as `code/src/dataloader`.

## Protocol (`run_seed4.py`)

- Source: the 14 other persons on day `i`, labelled. Target: person `k` on day `j`, all its windows, unlabelled during training (transductive, as in the paper; target labels are passed to nothing but the final scoring and the logged curve).
- Fixed 200 epochs, final epoch scored, no validation and no selection. The paper's reference configuration: Adam, batch 128, lr 5e-3 (encoders) / 5e-2 (attention, classifier), weight decay 1e-3, 16 heads, hidden 128.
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

## Kaggle

Upload `seed4_features.npz` and `seed4_meta.csv` as a **private** Kaggle dataset (SEED-IV licence), turn on a GPU, then in one cell:

```
!git clone -q https://github.com/xchilryhkang/UDA_EEG_EM_Emo.git
!python UDA_EEG_EM_Emo/code/baselines/HADUA/run_seed4.py
```

The data folder is found under `/kaggle/input` and results go to `/kaggle/working/hadua_seed4/` (`summary.txt`, `per_person.csv`, `per_run.csv`, `runs.jsonl`, `preds/`). A run takes about 65 s on a laptop GPU, so all 405 take about 7 h; if a session ends, run the same command again in a new session with the previous output attached (copy it to `/kaggle/working/hadua_seed4`): finished runs are skipped. `--arms U` (270 runs) or `--seeds 0` split the work.
