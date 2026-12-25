# tang2026-hadua: HADUA: Hierarchical Attention and Dynamic Uniform Alignment for Robust Cross-Subject Emotion Recognition

- Authors: Jiahao Tang, Youjun Li, Yangxuan Zheng, Xiangting Fan, Siyuan Lu, Nuo Zhang, Zi-Gang Huang. arXiv 2601.21488v1 (29 Jan 2026).
- Level B. Read: full text.
- Setting: cross-subject UDA with pseudo-labels. Modalities: EEG + EM. Missing modality: no.

## Problem and assumptions
- Modality heterogeneity plus inter-subject shift; pseudo-label noise and class imbalance during adaptation (Abstract).

## Method
- Hierarchical attention: intra-modal temporal attention (bi-GRU for EEG, 1-D CNN for EM) and EM-to-EEG cross-modal attention.
- Confidence-aware soft Gaussian weighting of target pseudo-labels with an adaptive threshold (instead of a fixed 0.95).
- Uniform alignment loss regularising the class distribution of pseudo-labels; MMD-based conditional alignment with a time-varying strength.

## Datasets, splits, metrics
- SEED and SEED-IV, cross-subject. Adam 1e-4, up to 100 epochs, **early stopping on "validation accuracy"**; the validation data are not specified. Accuracy, macro-F1, AUC.

## Key results
- Table II: SEED 94.68 accuracy, 94.69 macro-F1, AUC 97.68; SEED-IV 92.00 accuracy, 92.88 macro-F1.
- Table IV ablation: plain feed-forward network 85.18 (SEED) / 81.00 (SEED-IV); adding attention fusion 90.94 / 88.94.
- Table III: lower spread of per-class accuracies than CSMM and MHESA.

## Limitations stated by the authors
- Not found in the parts read.

## Limitations I see
- Validation set for early stopping is not described; if it is the target subject, this is test-set selection.
- No missing or corrupted EM experiments despite "robust" in the title.

## Code and data
- Code to be released.

## Relations and conflicts
- Uniform class-distribution regulariser resembles the uniform prediction alignment in chen2026-testtime. Results comparable in level to zhu2025-multimodal and wang2026-ufama, and conflicting with strict-protocol numbers in shi2026-contextaware.
