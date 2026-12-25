# niu2022-efficient: Efficient Test-Time Model Adaptation without Forgetting (EATA)

- Authors: Shuaicheng Niu, Jiaxiang Wu, Yifan Zhang, Yaofo Chen, Shijian Zheng, Peilin Zhao, et al. ICML 2022.
- Level B (standard baseline). Read: full text (abstract and method).
- Setting: fully test-time adaptation, online. Images.

## Problem and assumptions
- Backward passes on every sample are costly; TTA causes forgetting on in-distribution data; high-entropy samples give noisy gradients (Abstract).

## Method
- Sample selection: adapt only on reliable (low-entropy) and non-redundant samples (diverse relative to a moving-average prediction); Fisher-information regulariser computed from a small set of in-distribution test samples to prevent forgetting.

## Datasets, splits, metrics
- CIFAR-10-C, ImageNet-C, ImageNet-R. Error and number of backward passes.

## Key results
- Reported improved accuracy with fewer backward passes and less forgetting than Tent (tables not re-recorded).

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Entropy threshold depends on the number of classes; the anti-forgetting Fisher needs some clean data.

## Code and data
- Code: https://github.com/mr-eggplant/EATA.

## Relations and conflicts
- Strongest baseline overall in mohapatra2026-sourcelearned; collapses on LVLMs under missing modality (aslam2026-ttsdfar).
