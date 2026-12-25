# niu2023-stable: Towards Stable Test-Time Adaptation in Dynamic Wild World (SAR)

- Authors: Shuaicheng Niu, Jiaxiang Wu, Yifan Zhang, Zhiquan Wen, Yaofo Chen, Peilin Zhao, et al. ICLR 2023.
- Level B (standard baseline). Read: full text (abstract and method).
- Setting: fully test-time adaptation, online, under "wild" conditions. Images.

## Problem and assumptions
- TTA fails or harms performance under (1) mixed shifts, (2) small batch sizes, (3) online imbalanced label distribution shifts; BatchNorm is a key cause of instability (Abstract).

## Method
- Use batch-agnostic norms (GroupNorm / LayerNorm); sharpness-aware and reliable entropy minimisation: drop samples with large gradients (high entropy) and seek flat minima; model recovery when collapse is detected.

## Datasets, splits, metrics
- ImageNet-C under the three wild settings (ResNet-50-GN, ViT). Accuracy.

## Key results
- Abstract: SAR is more stable than prior methods in all three wild settings.

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Still entropy-based; the imbalance setting tested is label-shifted streams of images, not short per-subject streams.

## Code and data
- Code: https://github.com/mr-eggplant/SAR.

## Relations and conflicts
- Its three failure conditions (small batches, label-imbalanced streams, mixed shifts) all hold for online per-subject EEG + EM adaptation. Baseline in li2023-ttime and li2026-calibrating.
