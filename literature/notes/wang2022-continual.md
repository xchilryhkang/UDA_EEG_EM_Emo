# wang2022-continual: Continual Test-Time Domain Adaptation (CoTTA)

- Authors: Qin Wang, Olga Fink, Luc Van Gool, Dengxin Dai. CVPR 2022.
- Level B (standard baseline). Read: full text (abstract and method).
- Setting: continual test-time adaptation (non-stationary, sequentially changing target), source-free, online. Images.

## Problem and assumptions
- Under continually changing targets, pseudo-labels become unreliable, leading to error accumulation and catastrophic forgetting (Abstract).

## Method
- Weight-averaged (EMA teacher) and augmentation-averaged pseudo-labels to reduce error accumulation; stochastic restoration of a small fraction of weights to the source values to avoid forgetting.

## Datasets, splits, metrics
- CIFAR-10-C, CIFAR-100-C, ImageNet-C continual; Cityscapes to ACDC segmentation. Error / mIoU.

## Key results
- Reported lower error than Tent and other baselines over long continual sequences (tables not re-recorded).

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Many augmented forward passes per sample; cost matters for wearable deployment.

## Code and data
- Code link not found in the extracted text.

## Relations and conflicts
- Added to core B on the human's request. Teacher EMA + restoration is the template for UP2D's gated EMA (nguyen2026-up2d) and RMT (dobler2023-robust).
