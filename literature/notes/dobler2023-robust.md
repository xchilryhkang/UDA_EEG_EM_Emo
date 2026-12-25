# dobler2023-robust: Robust Mean Teacher for Continual and Gradual Test-Time Adaptation (RMT)

- Authors: Mario Döbler, Robert A. Marsden, Bin Yang. CVPR 2023.
- Level B (standard baseline). Read: full text (abstract and method).
- Setting: continual and gradual TTA (sequence of shifts), source-free and source-available variants. Images.

## Problem and assumptions
- Long test sequences cause error accumulation in self-training; some shifts evolve gradually (Abstract).

## Method
- Mean teacher with symmetric cross-entropy (instead of cross-entropy) as the consistency loss, justified by gradient properties; contrastive learning to pull test features toward the source feature space (using source prototypes in the source-free setting).

## Datasets, splits, metrics
- CIFAR-10-C, CIFAR-100-C, ImageNet-C continual and gradual benchmarks; domain-generalisation datasets. Error.

## Key results
- Reported state of the art for continual and gradual TTA (tables not re-recorded).

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Relies on reasonably large test streams per domain; per-subject EEG streams are short.

## Code and data
- Code: https://github.com/mariodoebler/test-time-adaptation.

## Relations and conflicts
- Mean-teacher TTA reference with wang2022-continual (CoTTA) and tarvainen2017-mean.
