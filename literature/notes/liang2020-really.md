# liang2020-really: Do We Really Need to Access the Source Data? Source Hypothesis Transfer for Unsupervised Domain Adaptation (SHOT)

- Authors: Jian Liang, Dapeng Hu, Jiashi Feng. ICML 2020.
- Level B (standard baseline). Read: full text (method; numbers not re-recorded).
- Setting: source-free UDA, offline (all unlabelled target data). Images; single modality.

## Problem and assumptions
- Source data cannot be shared; only a trained source model is available (Abstract).

## Method
- Freeze the source classifier (hypothesis); adapt the feature extractor with information maximisation (per-sample entropy minimisation + diversity of the batch-mean prediction) and self-supervised pseudo-labels from class centroids (k-means-style clustering in feature space).

## Datasets, splits, metrics
- Digits, Office, Office-Home, VisDA-C (closed-set, partial-set, open-set). Accuracy.

## Key results
- Reported state of the art among UDA methods at the time on these benchmarks (tables not re-recorded).

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- The diversity term assumes a near-uniform target class distribution; offline access to the full target set.

## Code and data
- Code: https://github.com/tim-learn/SHOT.

## Relations and conflicts
- Template for EEG SFDA papers (imtiaz2026-practical, wang2025-contrastive, bingtao2025-prodg use SHOT-style IM or centroid pseudo-labels). SHOT-IM is a baseline in li2023-ttime.
