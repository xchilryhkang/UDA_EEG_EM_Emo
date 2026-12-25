# nguyen2026-up2d: UP2D: Uncertainty-aware Progressive Pseudo-label Denoising for Source-Free Domain Adaptive Medical Image Segmentation

- Authors: Quang-Khai Bui-Tran, Thanh-Huy Nguyen, Manh D. Ho, Thinh B. Lam, Vi Vu, Hoang-Thien Nguyen, Phat Huynh, Ulas Bagci. arXiv 2510.26826v1 (Oct 2025); journal preprint.
- Level B. Read: full text.
- Setting: source-free UDA, fundus segmentation, plus an open-domain (unseen) setting. Single modality.

## Problem and assumptions
- Prior pseudo-label SFDA (DPL, CPR, CBMT) uses fixed source-model pseudo-labels or ignores the evolving target distribution and class imbalance (Sec. 1).

## Method
- Teacher-student pipeline: the teacher generates pseudo-labels and denoises them with Refined Prototype Filtering, using progressively updated target prototypes built from low-uncertainty pixels.
- Uncertainty-guided EMA: the teacher absorbs the student only when the student is not unstable (rejects poor student versions).
- Quantile-based entropy minimisation on uncertain pixels only.

## Datasets, splits, metrics
- Two fundus target domains (RIM-ONE-r3, Drishti-GS) and an open-domain set; Dice, ASSD.

## Key results
- Text: state of the art on both targets; largest gains on the small optic cup; open-domain C+O setting +2.02 Dice and -2.48 ASSD over the second-best method (Table 3); outperforms the source-dependent UDA method BEAL.

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Segmentation only; gating the EMA update needs an uncertainty threshold whose selection without target labels is not clear from the text read.

## Code and data
- Not checked.

## Relations and conflicts
- Named in the project scope (sub-area 3). Uncertainty-gated teacher updates relate to dobler2023-robust and to the EMA teacher in wang2022-continual (CoTTA).
