# liu2025-libeer: LibEER: A Comprehensive Benchmark and Algorithm Library for EEG-based Emotion Recognition

- Authors: Huan Liu, Shusen Yang, Yuzhe Zhang, Mengze Wang, Fanyu Gong, Chengxi Xie, Guanjian Liu, Zejun Liu, Yong-Jin Liu, Bao-Liang Lu, Dalin Zhang. arXiv 2410.09767v3 (Jul 2025).
- Level B. Read: full text (tables partly garbled; numbers below are from the text).
- Setting: benchmark and library, EEG only. Subject-dependent and cross-subject tasks with train / validation / test splits.

## Problem and assumptions
- No convincing benchmark: papers differ in preprocessing, splits, and model selection; many lack a validation set, which risks leakage and inflated results (Sec. I).

## Method
- 17 methods reimplemented in PyTorch (replication within 10% of reported results required), six datasets (SEED, SEED-IV, SEED-V, DEAP, MAHNOB-HCI, MPED), unified preprocessing and a fixed split with a validation set for model selection; subjects split into train / validation / test for cross-subject.

## Key results
- Table IV: several models fall >5% below their reported results under the unified setup (GCBNet-BLS, RGNN, DBN, DAN).
- Observation 2: standard deviations of about 15-20% and "relatively low" cross-subject performance; subject variability "remains unaddressed".
- Observation 3: several deep models do not beat an SVM baseline; lack of validation sets inflates reported numbers.
- Tables VII-VIII: best-validation-epoch selection beats last-epoch and early-loss-plateau selection; random seed alone changes results by up to about 20% (CDCN).

## Limitations stated by the authors
- Replication imperfect for some models; future work adds settings and models (Sec. VI).

## Limitations I see
- EEG only; no multimodal or domain-adaptation-specific protocol (DA methods treated as ordinary models).

## Code and data
- Code: https://github.com/XJTU-EEG/LibEER.

## Relations and conflicts
- Supports the evaluation-flaw findings recorded for shao2025-pfctta, imtiaz2026-practical, zhu2025-multimodal and li2026-joint (selection on test data, missing validation sets). Companion multimodal benchmark: liu2026-libemer.
