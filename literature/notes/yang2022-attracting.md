# yang2022-attracting: Attracting and Dispersing: A Simple Approach for Source-Free Domain Adaptation (AaD)

- Authors: Shiqi Yang, Yaxing Wang, Kai Wang, Shangling Jui, Joost van de Weijer. NeurIPS 2022.
- Level B (standard baseline). Read: full text (abstract and method).
- Setting: source-free UDA, offline. Images.

## Problem and assumptions
- SFDA can be cast as unsupervised clustering: neighbours in feature space should share predictions, distant features should not (Abstract).

## Method
- Optimise an upper bound of a prediction-consistency objective with two terms: attract predictions of k nearest neighbours, disperse predictions of other (random batch) features. Relates SHOT, NRC and contrastive learning through discriminability and diversity.

## Datasets, splits, metrics
- Office-31, Office-Home, VisDA-C, DomainNet; also source-free open-set and partial-set DA. Accuracy.

## Key results
- Abstract: superior to prior methods; proposed as a simple strong SFDA baseline.

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Same neighbourhood-reliability concern as NRC for small per-subject target sets.

## Code and data
- Code: https://github.com/Albert0147/AaD_SFDA.

## Relations and conflicts
- Named in the project scope (general SFDA baselines). Successor of yang2021-exploiting.
