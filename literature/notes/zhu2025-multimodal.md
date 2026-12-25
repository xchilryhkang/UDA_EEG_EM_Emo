# zhu2025-multimodal: Multi-Modal Cross-Subject Emotion Feature Alignment and Recognition With EEG and Eye Movements (CSMM)

- Authors: Qi Zhu, Ting Zhu, Lunke Fei, Chuhang Zheng, Wei Shao, David Zhang, Daoqiang Zhang. IEEE TAFFC 16(3), 2025.
- Level B. Read: full text.
- Setting: cross-subject UDA (LOSO; unlabelled target subject used in training). Modalities: EEG + EM. Missing modality: not evaluated (only a design remark).

## Problem and assumptions
- Subject drift and modality heterogeneity; most fusion methods ignore cross-subject alignment (Sec. I).

## Method
- Dynamic adversarial DA on a shallow encoder per modality, with self-paced source selection: source subjects are added one at a time, closest to the target first (Algorithm 1).
- Self-attention per modality + cross-attention fusion; two contrastive losses (momentum encoders, queue) between synchronous EEG and EM samples plus a matching loss (Eq. 20-32).
- Decision-level use of the unimodal alignment heads "considering the problem of missing modality" (Sec. III), not tested.

## Datasets, splits, metrics
- SEED, SEED-IV, SEED-V (EEG + EM subjects). Cross-subject LOSO; intra-subject trial split also reported. Accuracy, AUC.
- **Grid search** over queue size, momentum, temperature, learning rate and training epochs (100-1000, step 50); no validation split is described (Sec. IV-C).

## Key results
- Table II (cross-subject multimodal): 94.96 (SEED), 89.82 (SEED-IV), 89.22 (SEED-V).
- Table III (intra-subject multimodal): 91.36 / 89.56 / 80.10 (lower than cross-subject on SEED and SEED-V).
- Ablations: self-paced source selection and each contrastive loss help (ablation tables; numbers not extracted cleanly).

## Limitations stated by the authors
- Not stated in the parts read.

## Limitations I see
- Hyperparameters including the number of epochs are grid-searched with no stated validation set, so test-subject selection is likely.
- Cross-subject accuracy exceeds intra-subject accuracy on SEED and SEED-V, which is unusual and suggests protocol effects (e.g. transductive target use, selection).
- Needs all source data at adaptation time.

## Code and data
- Code: https://github.com/xbrainnet/CSMM.

## Relations and conflicts
- Common baseline in wang2026-ufama (89.82 on SEED-IV quoted) and wu2026-aligning. Its numbers are far above the strict-protocol results in shi2026-contextaware.
