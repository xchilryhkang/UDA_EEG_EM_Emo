# karim2023-csfda: C-SFDA: A Curriculum Learning Aided Self-Training Framework for Efficient Source Free Domain Adaptation

- Authors: Nazmul Karim, Niluthpol Chowdhury Mithun, Abhinav Rajvanshi, Han-pang Chiu, Supun Samarasekera, Nazanin Rahnavard (UCF, SRI). CVPR 2023 (arXiv 2303.17132).
- Level B. Read: full text.
- Setting: source-free UDA, image classification and semantic segmentation. Single modality.

## Problem and assumptions
- Self-training SFDA (SHOT, NRC, G-SFDA, AdaContrast) memorises noisy pseudo-labels early, and label refinement needs a memory bank that is costly on edge devices (Abstract).

## Method
- Curriculum self-training: start from a small set of reliable pseudo-labels (reliability from confidence and consistency across augmentations) and grow the set over time; no memory bank.

## Datasets, splits, metrics
- Office-Home, VisDA, DomainNet, plus segmentation benchmarks. Accuracy / mIoU.

## Key results
- Table 3 (VisDA, ResNet-101): C-SFDA average 87.8 (last row of the ablation table "73.5 87.8 69.0" maps to Office-Home / VisDA / DomainNet averages in the extracted text; exact column mapping uncertain).
- Text: +3.5 points VisDA gain from curriculum selection (Sec. 5).

## Limitations stated by the authors
- Reliability of initial labels can be badly misleading under very large shifts; selection may become over-restrictive (Sec. 6).

## Limitations I see
- Image-classification setting; curriculum hyperparameters tuned per benchmark.

## Code and data
- Not checked.

## Relations and conflicts
- Curriculum selection of target pseudo-labels parallels the self-paced source selection in zhu2025-multimodal and the screening ratio in wu2026-ideal.
