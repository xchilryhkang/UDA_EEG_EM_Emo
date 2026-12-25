# shu2026-testtime: Test-time Adaptive Hierarchical Co-enhanced Denoising Network for Reliable Multimodal Classification (TAHCD)

- Authors: Shu Shen, C. L. Philip Chen, Tong Zhang (SCUT). arXiv 2601.07163v2 (Feb 2026).
- Level B. Read: full text (method and setup; numbers not recorded).
- Setting: multimodal classification under heterogeneous noise, with label-free test-time updates. Modalities: multi-omics (BRCA, ROSMAP) and image-text (CUB, Food-101). Unreliable modality: yes (synthetic noise).

## Problem and assumptions
- Low-quality multimodal data with heterogeneous noise; models do not generalise to unseen noise types (Abstract).

## Method
- Adaptive Stable Subspace Alignment (global, modality-specific and cross-modal noise removal) and Sample-Adaptive Confidence Alignment (instance level).
- Test-Time Cooperative Enhancement: label-free model update in response to input noise.

## Datasets, splits, metrics
- BRCA, ROSMAP, CUB, Food-101 with added noise. Accuracy / F1.

## Key results
- Reported as better than prior reliable-multimodal methods under seen and unseen noise (tables not extracted).

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- The model is trained with the noise-handling modules; test-time part is an add-on rather than a standalone SFDA method.

## Code and data
- Not checked.

## Relations and conflicts
- Confidence-based reliability per modality relates to wang2026-ufama and hu2026-gracd.
