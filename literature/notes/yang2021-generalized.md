# yang2021-generalized: Generalized Source-free Domain Adaptation (G-SFDA)

- Authors: Shiqi Yang, Yaxing Wang, Joost van de Weijer, Luis Herranz, Shangling Jui. ICCV 2021.
- Level B (standard baseline). Read: full text (abstract and method).
- Setting: source-free UDA where the adapted model must keep source performance. Images.

## Problem and assumptions
- SFDA methods ignore source performance after adaptation, which matters in practice (Abstract).

## Method
- Local structure clustering (consistency with nearest neighbours, memory bank) for target adaptation; sparse domain attention: binary domain-specific channel masks so source and target activate different feature channels, limiting forgetting.

## Datasets, splits, metrics
- Office-Home, VisDA-C (also continual DA). Accuracy on target and source.

## Key results
- Reported target accuracy comparable to SFDA state of the art while keeping source accuracy (tables not re-recorded).

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Domain-specific masks require knowing the domain identity at test time.

## Code and data
- Code: https://github.com/Albert0147/G-SFDA.

## Relations and conflicts
- Added to core B on the human's request. Forgetting of source performance matters if a deployed EEG + EM model is reused across many new subjects.
