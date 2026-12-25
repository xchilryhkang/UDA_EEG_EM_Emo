# jimenezguarneros2025-multimodal2: Multi-modal supervised domain adaptation with a multi-level alignment strategy and consistent decision boundaries (MACDB)

- Authors: Magdiel Jiménez-Guarneros, Gibran Fuentes-Pineda (UNAM). Knowledge-Based Systems 315 (2025) 113238.
- Level B. Read: full text.
- Setting: cross-subject **supervised** DA (a few labelled target samples per class: "recalibration data"), LOSO. Modalities: EEG + EM. Missing modality: no. Robustness to EEG perturbation via adversarial consistency.

## Problem and assumptions
- Sub-optimal alignment across subjects; EEG noise causes errors near decision boundaries (Abstract).
- Explicitly questions the usual assumption that recalibration (target) data share the distribution of the test data, e.g. using test-set mean and variance (Sec. 1).

## Method
- Three-level alignment: modality-specific batch normalisation, angular cosine distance between modalities, JMMD across domains; virtual-adversarial consistency on EEG inputs for robust decision boundaries.

## Datasets, splits, metrics
- SEED, SEED-IV, SEED-V; LOSO; at most 20 (or 10) labelled target samples per class. Two settings: test data assumed to share the target recalibration distribution, or not. Accuracy, F1, AUC; corrected significance tests.

## Key results
- Conclusion: average over sessions **86.68 / 85.03 / 86.48** (SEED / SEED-IV / SEED-V) when test data are assumed to follow the target distribution, but **69.44 / 71.00 / 71.90** when this assumption is dropped. The same method loses 13-17 points from the protocol choice alone.
- Ablation: consistent decision boundaries +2.0 points on SEED-IV (Sec. 4.2).

## Limitations stated by the authors
- Must be redesigned for more modalities; only a basic feed-forward network explored (Sec. 5).

## Limitations I see
- Needs labelled target data and source data.
- Hyperparameters chosen from grids; the selection data are not clearly separated from test data in the text I read.

## Code and data
- No code link found.

## Relations and conflicts
- Gives direct, same-method evidence that normalisation/recalibration assumptions inflate SEED-family accuracies by 13-17 points; relevant to the transductive session standardisation in shi2026-contextaware and hu2026-gracd, and to the high numbers in zhu2025-multimodal and wang2026-ufama.
