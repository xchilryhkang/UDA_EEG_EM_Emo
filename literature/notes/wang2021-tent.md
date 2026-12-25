# wang2021-tent: Tent: Fully Test-time Adaptation by Entropy Minimization

- Authors: Dequan Wang, Evan Shelhamer, Shaoteng Liu, Bruno Olshausen, Trevor Darrell. ICLR 2021.
- Level B (standard baseline). Read: full text (abstract and method; numbers not re-recorded).
- Setting: fully test-time adaptation (source model + unlabelled test batches, online). Images; single modality.

## Problem and assumptions
- Only the model and test data are available during testing; a shifted batch is informative enough to re-estimate normalisation statistics (Abstract).

## Method
- Minimise prediction entropy on each test batch, updating only BatchNorm affine parameters, with test-batch normalisation statistics. One epoch, online.

## Datasets, splits, metrics
- CIFAR-10/100-C, ImageNet-C; SFDA on digits (SVHN to MNIST/MNIST-M/USPS), GTA to Cityscapes, VisDA-C. Error rate.

## Key results
- Abstract: new state-of-the-art error on ImageNet-C at the time; improvements on all listed SFDA benchmarks in one epoch.

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Depends on BatchNorm and reasonably large, class-mixed batches; fails with small or label-imbalanced batches (shown by niu2023-stable).

## Code and data
- Code: https://github.com/DequanWang/tent.

## Relations and conflicts
- Baseline in nearly every TTA paper here. Collapses under missing modality in multimodal settings (aslam2026-ttsdfar, chen2026-testtime, ramazanova2025-test), but matches or beats multimodal TTA on heterogeneous wearable sensors (mohapatra2026-sourcelearned).
