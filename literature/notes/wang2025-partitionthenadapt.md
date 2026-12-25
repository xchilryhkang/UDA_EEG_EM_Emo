# wang2025-partitionthenadapt: Partition-Then-Adapt: Combating Prediction Bias for Reliable Multi-Modal Test-Time Adaptation (PTA)

- Authors: Guowei Wang, Fan Lyu, Changxing Ding (SCUT, CASIA). NeurIPS 2025.
- Level B. Read: full text (main results from the abstract).
- Setting: source-free online multimodal TTA with shifts in several modalities at once. Modalities: audio + video. Missing modality: no.

## Problem and assumptions
- When multiple modalities shift together, predictions collapse toward a few classes (prediction bias), and confidence-based sample selection picks unreliable samples (Abstract).

## Method
- Partition and Debiased Reweighting (PDR): compare each sample's predicted-label frequency with the batch average to split the batch into likely reliable and unreliable subsets; quantile-based weights from bias and confidence; weighted entropy loss (minimise on reliable, discourage on unreliable).
- Attention-Guided Alignment (AGA): regularises attention toward meaningful multimodal cues.

## Datasets, splits, metrics
- New benchmarks Kinetics50-MC and VGGSound-MC (both modalities corrupted), CAV-MAE backbone. Accuracy. Baselines include Tent, EATA, READ, SuMi.

## Key results
- Abstract: +6.1 points over the state of the art on Kinetics50-MC and +5.8 on VGGSound-MC.

## Limitations stated by the authors
- Efficiency could be improved; tested on one GPU (Appendix H).

## Limitations I see
- Batch-level label-frequency partition assumes roughly balanced classes within each batch; small, temporally correlated batches (one subject's trial) violate this.

## Code and data
- Code: https://github.com/MPI-Lab/PTA.

## Relations and conflicts
- mohapatra2026-sourcelearned finds PTA strong on homogeneous IMU data but weaker than TENT/EATA on heterogeneous wearable data, a caution for EEG + EM.
