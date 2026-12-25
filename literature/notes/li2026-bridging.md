# li2026-bridging: Bridging Modalities via Progressive Re-alignment for Multimodal Test-Time Adaptation (BriMPR)

- Authors: Jiacheng Li, Songhe Feng (Beijing Jiaotong University). AAAI 2026 (arXiv 2511.22862v2).
- Level B. Read: full text (method; result tables not re-extracted).
- Setting: source-free online multimodal TTA. Modalities: audio + video. Missing modality: masking is used to build modality combinations during adaptation, not as the evaluated shift.

## Problem and assumptions
- Different modalities shift by different amounts, coupling unimodal shallow feature shift with cross-modal semantic misalignment (Abstract).

## Method
- Divide and conquer: per-modality prompt tuning calibrates each unimodal global feature distribution toward stored source statistics (initial re-alignment).
- Credible pseudo-labels assigned to combinations of masked and complete modalities, with inter-modal instance-wise contrastive learning to refine alignment.

## Datasets, splits, metrics
- Corruption benchmarks (Kinetics50-C, VGGSound-C) and real-world shift benchmarks. Accuracy.

## Key results
- Reported as best on its benchmarks. In li2026-calibrating, BriMPR averages 65.9 on Kinetics50-C video corruption (best competitor there) but falls below the source model under missing modalities (64.5 vs 64.9).

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Requires source feature statistics for calibration (source-free but not statistics-free).

## Code and data
- Code: https://github.com/Luchicken/BriMPR.

## Relations and conflicts
- Masked-plus-complete combinations for pseudo-labelling relate to ramazanova2025-test and aslam2026-ttsdfar.
