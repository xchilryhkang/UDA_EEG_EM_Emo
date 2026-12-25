# litrico2023-guiding: Guiding Pseudo-labels with Uncertainty Estimation for Source-free Unsupervised Domain Adaptation

- Authors: Mattia Litrico, Alessio Del Bue, Pietro Morerio (IIT). CVPR 2023 (arXiv 2303.03770).
- Level B. Read: full text.
- Setting: source-free UDA, image classification. Single modality.

## Problem and assumptions
- Pseudo-labels are inevitably noisy; contrastive SFDA (AdaContrast) suffers as noisy labels accumulate (Sec. 1, Fig. 5).

## Method
- Pseudo-labels refined by aggregating predictions of nearest neighbours in feature space; their uncertainty (entropy of the aggregated neighbour predictions) reweights the classification loss.
- Contrastive target regulariser with negative-pair exclusion: pairs whose pseudo-labels agree over a temporal queue of the last T = 5 predictions are not used as negatives.

## Datasets, splits, metrics
- VisDA-C, DomainNet (and PACS / Office-31 in tables). Accuracy.

## Key results
- Abstract: +1.8 points over the state of the art on VisDA-C and DomainNet.
- Table 3 (VisDA-C, ResNet-101): per-class row of "Ours" includes average about 90.0 (row ends 90.0).
- Ablation: uncertainty reweighting adds 4.2 points; T = 1 (no temporal queue) is worst (Fig. 4).

## Limitations stated by the authors
- Overhead of maintaining a queue (Sec. 5).

## Limitations I see
- Neighbourhood aggregation assumes target features already cluster by class; with very small per-subject EEG target sets this assumption is weaker.

## Code and data
- Code: https://github.com/MattiaLitrico/Guiding-Pseudo-labels-with-Uncertainty-Estimation-for-Source-free-Unsupervised-Domain-Adaptation (truncated in text; repository by MattiaLitrico).

## Relations and conflicts
- Builds on chen2022-contrastive (AdaContrast) and yang2021-exploiting (NRC). Uncertainty-weighted pseudo-labels relate to wang2026-ufama's confidence screening.
