# chen2022-contrastive: Contrastive Test-Time Adaptation (AdaContrast)

- Authors: Dian Chen, Dequan Wang, Trevor Darrell, Sayna Ebrahimi. CVPR 2022.
- Level B (standard baseline). Read: full text (abstract and method).
- Setting: source-free adaptation (test-time, but with multiple passes over target data). Images.

## Problem and assumptions
- Self-training alone accumulates pseudo-label noise; contrastive learning from a source-initialised encoder can improve target features (Abstract).

## Method
- MoCo-style contrastive learning on target data (source-initialised encoder), excluding same-class negatives according to pseudo-labels; online pseudo-labels refined by soft voting among nearest neighbours in a memory queue; weak-strong augmentation.

## Datasets, splits, metrics
- VisDA-C, DomainNet-126. Accuracy.

## Key results
- Abstract: state of the art on major benchmarks with memory efficiency, insensitivity to hyperparameters, and better calibration.

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- litrico2023-guiding shows AdaContrast's refined pseudo-label accuracy degrades over adaptation (Fig. 5 there).

## Code and data
- Project page: sites.google.com/view/adacontrast.

## Relations and conflicts
- Named in the project scope. Contrastive SFDA for EEG (wang2025-contrastive) follows this line.
