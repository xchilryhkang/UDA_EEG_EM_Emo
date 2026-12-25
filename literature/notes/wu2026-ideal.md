# wu2026-ideal: IDEAL: A Multimodal Domain Adaptation Framework for EEG-Eye Emotion Recognition

- Authors: Yang Wu, Changde Du, He Chen, Tzyy-Ping Jung, Jinpeng Li. arXiv 2609.39421v1 (30 Sep 2026).
- Level B. Read: full text.
- Setting: cross-subject UDA with pseudo-label instance expansion, LOSO (intra-session and all-session). Modalities: EEG + EM. Missing modality: no.

## Problem and assumptions
- Unimodal DA paradigms ignore multimodal heterogeneity; feature-level alignment alone ignores data-level discrepancy (Abstract).
- Consensus among several base classifiers (RF, ExtraTrees, CatBoost) identifies reliable target samples.

## Method
- Stage 1: multi-model collaborative screening selects high-consensus target samples, which are added with pseudo-labels to the source set ("domain expansion"); an adaptive ratio balances quantity and quality; a bound argues expansion tightens target risk.
- Stage 2: hierarchical adversarial alignment (low-level to semantic) with angular-margin and contrastive constraints.

## Datasets, splits, metrics
- SEED, SEED-IV, SEED-V, SEED-VII. Intra-session LOSO and all-session LOSO. Accuracy +/- std.

## Key results
- Table I (intra-session LOSO): averages 95.69 (SEED), 94.27 (SEED-IV), 94.75 (SEED-V); runner-up CSMM 94.96 on SEED.
- Table II (all-session LOSO): 94.31 (SEED), 86.79 (SEED-IV), 88.13 (SEED-V); MMDA 94.82 / 85.54 / 86.77.
- Fig. 3: inverted-U relation between screening ratio and accuracy.

## Limitations stated by the authors
- Screening depends on the diversity and accuracy of the base classifiers (failure on Subject 10); higher offline cost of Stage 1 (Sec. VI).

## Limitations I see
- No validation split or model-selection procedure described in the parts read; needs source data.
- Consensus across classifiers trained on the same fused features is a proxy for reliability that ignores which modality is unreliable.

## Code and data
- Code: https://github.com/WY-BCI-Club/IDEAL.

## Relations and conflicts
- Same group as wu2026-aligning (GUARD). Pseudo-label screening for EEG + EM, related to wang2026-ufama (confidence screening) and to the teacher-student denoising sub-area.
