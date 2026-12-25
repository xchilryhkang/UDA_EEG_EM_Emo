# guo2025-bridging: Bridging the Gap for Test-Time Multimodal Sentiment Analysis (CASP)

- Authors: Zirun Guo, Tao Jin, Wenlong Xu, Wang Lin, Yangyang Wu (Zhejiang University). AAAI 2025 (arXiv 2412.07121v2).
- Level B. Read: full text (method and setup).
- Setting: source-free TTA for multimodal sentiment analysis (regression), cross-dataset shifts. Modalities: text, audio, video. Missing modality: used as augmentation (modalities replaced by zeros or dropped).

## Problem and assumptions
- Existing TTA relies on probabilistic outputs (entropy) and single modalities, which do not fit regression-style MSA (Abstract).

## Method
- Contrastive Adaptation: consistency between original and augmented views (including modality dropout / zeroed modalities).
- Stable Pseudo-label generation: self-training on pseudo-labels chosen for stability across adaptation steps, minimising empirical risk.

## Datasets, splits, metrics
- CMU-MOSI, CMU-MOSEI, CH-SIMS with cross-dataset transfer (e.g. English to Chinese). MAE, correlation, accuracy.

## Key results
- Reported improvements over source and TTA baselines across cross-dataset pairs (tables not extracted).

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Not physiological; shift is cross-dataset rather than cross-subject.

## Code and data
- Code: https://github.com/zrguo/CASP.

## Relations and conflicts
- Same first author as guo2025-smoothing (SuMi). Modality dropout as a test-time augmentation links to the augmentation sub-area. Listed as a baseline in chen2026-testtime.
