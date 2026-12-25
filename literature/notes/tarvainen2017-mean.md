# tarvainen2017-mean: Mean teachers are better role models: Weight-averaged consistency targets improve semi-supervised deep learning results

- Authors: Antti Tarvainen, Harri Valpola. NeurIPS 2017.
- Level B (foundational method). Read: full text (abstract and method).
- Setting: semi-supervised learning. Images.

## Problem and assumptions
- Temporal Ensembling updates targets only once per epoch, which is unwieldy for large datasets (Abstract).

## Method
- Teacher = exponential moving average of student weights; consistency loss between student and teacher predictions under noise/augmentation.

## Datasets, splits, metrics
- SVHN, CIFAR-10, ImageNet with few labels. Error rate.

## Key results
- Abstract: 4.35% error on SVHN with 250 labels (better than Temporal Ensembling with 1000 labels); with ResNets, CIFAR-10 (4000 labels) 10.55% to 6.28% and ImageNet (10% labels) 35.24% to 9.11%.

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Not a domain-adaptation method; its use in SFDA/TTA depends on reliable teacher pseudo-labels.

## Code and data
- Code: https://github.com/CuriousAI/mean-teacher.

## Relations and conflicts
- Added to core B on the human's request. Basis of CBMT (tang2023-sourcefree2), RMT (dobler2023-robust), CoTTA (wang2022-continual) and UP2D (nguyen2026-up2d).
