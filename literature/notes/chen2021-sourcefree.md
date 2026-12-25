# chen2021-sourcefree: Source-Free Domain Adaptive Fundus Image Segmentation with Denoised Pseudo-Labeling (DPL)

- Authors: Cheng Chen, Quande Liu, Yueming Jin, Qi Dou, Pheng-Ann Heng (CUHK). MICCAI 2021 (arXiv 2109.09735).
- Level B. Read: full text.
- Setting: source-free UDA, medical image segmentation (optic disc / cup), cross-scanner shift. Single modality.

## Problem and assumptions
- Only a source model and unlabelled target images are available; pseudo-labels from the source model are noisy under shift (Abstract).

## Method
- Pseudo-labels from the source model; pixel-level denoising by uncertainty (Monte Carlo dropout variance) and class-level denoising by distance to class prototypes (foreground / background), keeping labels where both agree; self-training on the selected pixels.

## Datasets, splits, metrics
- Fundus segmentation, REFUGE source to RIM-ONE-r3 and Drishti-GS targets; Dice, ASD.

## Key results
- Text: 90.13% and 96.39% Dice on the two targets (disc), comparable or better than source-dependent UDA methods (Sec. 3).

## Limitations stated by the authors
- Assumes a minor domain shift where pseudo-labels are meaningful; severe shifts (cross-modality) leave too few positive pseudo-labels (Sec. 4).

## Limitations I see
- Segmentation-specific (pixel-level); one-shot pseudo-label generation (not progressive).

## Code and data
- Code: https://github.com/cchen-cc/SFDA-DPL.

## Relations and conflicts
- Baseline lineage for tang2023-sourcefree2 (CBMT) and nguyen2026-up2d (UP2D). Combines uncertainty and prototype agreement, a pattern reused in EEG SFDA (bingtao2025-prodg uses prototypes).
