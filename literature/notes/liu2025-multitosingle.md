# liu2025-multitosingle: Multi-to-Single: Reducing Multimodal Dependency in Emotion Recognition Through Contrastive Learning (M2S)

- Authors: Yan-Kai Liu, Jinyu Cai, Bao-Liang Lu, Wei-Long Zheng (SJTU, BCMI). Venue: AAAI-25, pp. 1438-1446.
- Level A. Read: full text.
- Setting: cross-modal / missing-modality learning, **subject-dependent**, no domain adaptation. Modalities: EEG + EM (SEED family), EEG + PPS (DEAP), EEG + ECG (DREAMER). Missing modality: yes (only one modality at fine-tuning and test).

## Problem and assumptions
- All modalities are hard to obtain at once in practice (EEG noise, eye tracker distance and focus) (Introduction).
- Paired unlabelled multimodal data are available for pre-training; downstream training and testing use a single modality, possibly a different one from the fine-tuning modality (e.g., fine-tune on EEG, test on EYE).

## Method
- Per modality: Transformer emotion-related (ER) encoder and MLP emotion-independent (EI) encoder, kept apart with a CLUB mutual-information upper bound (Eq. 1); per-modality decoders with reconstruction loss (Eq. 2).
- Cross-modal InfoNCE on pooled embeddings (Eq. 3) and Multi-to-Multi CPC: LSTM context from both modalities predicts future embeddings of each modality (Eq. 8-13).
- STS attention for electrode signals: keys and values average time t, t-1 and the first step of the window (Eq. 4-7).
- Fine-tuning: frozen ER encoder plus a new two-layer MLP classifier on one modality.

## Datasets, splits, metrics
- SEED (12 subjects with EEG + EM, 3 sessions), SEED-IV (15), SEED-V (16), DEAP, DREAMER (Table 2). DE features (62 x 5); EM 33 features (31 listed for SEED-IV in Table 2).
- Subject-dependent trial splits: SEED 9:6, SEED-IV 16:8, SEED-V 10:5 clips; DEAP 4-fold, DREAMER 3-fold.
- Balanced accuracy and Cohen's kappa (SEED family); balanced accuracy and F1 (DEAP, DREAMER).
- Baselines: BDAE-regressor, BDAE-cGAN, ECO-FET, CLIP (same encoders), Uni-Code; supervised multimodal BDAE, ETF, VigilanceNet, MAET (Table 4).

## Key results
- Table 4 (EEG-only fine-tuning and testing, balanced accuracy %): SEED M2S 93.18 vs MAET 93.38 (multimodal, best); SEED-IV M2S 85.47 vs MAET 83.81; SEED-V M2S 81.22 vs ETF 77.29. Same encoder without pre-training (M2S (S)): 87.50, 83.26, 72.14.
- Text: cross-modal tasks improve by "over 5 percentage points" over the next-best method, up to over 10 (t-test p < 0.05). The PDF text of Table 1 is scrambled, so I do not copy per-cell values from it.

## Limitations stated by the authors
- None stated explicitly.

## Limitations I see
- Subject-dependent only: no cross-subject shift, so it does not address the project's setting; train and test come from the same subject and session.
- Pre-training needs paired multimodal data; EM may be missing entirely at test but is never partly missing or corrupted.
- Hyperparameters (window length, prediction steps) are tuned on the reported results (Fig. 5 "within the same hyperparameter tuning range"); no separate validation split is described.
- Fixed clip-label mapping in SEED means trial-level splits are clip-disjoint, which is fine, but sessions are pooled.

## Code and data
- Code: https://github.com/Arcee-LYK/Multi-to-Single. Public datasets.

## Relations and conflicts
- BCMI lab line with jiang2023-multimodal (MAET, flexible modality inputs) and ECO-FET. Cited as the subject-dependent missing-modality reference for EEG + EM.
- Tier remark: missing-modality EEG + EM but no domain shift; it fits level A only through the missing-modality criterion. I keep it in A (no change), flagged here for Stage 3.
