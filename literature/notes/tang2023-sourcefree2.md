# tang2023-sourcefree2: Source-Free Domain Adaptive Fundus Image Segmentation with Class-Balanced Mean Teacher (CBMT)

- Authors: Longxiang Tang, Kai Li, Chunming He, Yulun Zhang, Xiu Li. MICCAI 2023 (arXiv 2307.09973).
- Level B. Read: full text (method and key claims; Dice table not re-extracted).
- Setting: source-free UDA, fundus segmentation. Single modality.

## Problem and assumptions
- Pseudo-label self-training is unstable (abrupt wrong labels damage the model) and ignores severe class imbalance (tiny cup region) (Abstract).

## Method
- Weak-strong mean teacher: the EMA teacher produces pseudo-labels from weakly augmented images; the student learns on strongly augmented images; the slowly updated teacher stabilises training.
- Class-balanced pseudo-labelling: class-wise thresholds / reweighting so that minority (foreground) classes keep enough labels.

## Datasets, splits, metrics
- Same fundus benchmarks as chen2021-sourcefree (Dice, ASSD).

## Key results
- Reported as state of the art over DPL and other SFDA baselines on the fundus targets (Tables 1-2; exact values not recorded here).

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Imbalance handling is tuned for segmentation foreground/background.

## Code and data
- Code: https://github.com/lloongx/SFDA-CBMT.

## Relations and conflicts
- Mean-teacher SFDA reference (with tarvainen2017-mean, dobler2023-robust); class balance relevant to imbalanced per-subject emotion streams.
