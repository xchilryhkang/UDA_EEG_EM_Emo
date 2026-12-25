# lei2025-twolevel: Two-Level Test-Time Adaptation in Multimodal Learning (2LTTA)

- Authors: Jixiang Lei, Franz Pernkopf (TU Graz). Venue: IJCNN 2025 (DOI 10.1109/IJCNN64981.2025.11228216).
- Level A. Read: full text.
- Setting: multimodal TTA, source-free, single target domain. Modalities: audio + video (CAV-MAE). Missing modality: no; one modality corrupted.

## Problem and assumptions
- READ adapts only the fusion layer; intra-modal shift in the corrupted modality's encoder is left unaddressed (Sec. I).
- **The corrupted modality is assumed known**: only its encoder's shallow attention modules are adapted while the clean encoder is frozen (Sec. III-A). zhang2025-analytic points out this prior-knowledge requirement.

## Method (Sec. III)
- Intra-modality: EATA-weighted Shannon entropy on the corrupted encoder's output embedding (Eq. 1-3), updating LN and the projection layers of the first 5 attention blocks.
- Cross-modality: SHOT-style diversity loss on the fused output (Eq. 4), updating fusion Q/K/V and projection layers and LN. Total loss with lambda = 0.5 (Eq. 6).

## Datasets, splits, metrics
- Kinetics50-C (video or audio corrupted) and VGGSound-C (audio corrupted), severity 5 and 3. Accuracy, 5 runs. Baselines: Tent, EATA, SAR, READ.

## Key results
- Table II (Kinetics50-C video, severity 5, average): source 59.9; Tent 59.4; EATA 60.1; SAR 59.8; READ 62.5; 1LTTA intra 62.2; 1LTTA cross 65.4; 2LTTA 66.2.
- Table III (Kinetics50-C audio): source 69.3; READ 71.1; 2LTTA 72.5.
- Table IV (VGGSound-C audio): source 25.6; Tent 4.5; READ 32.4; 1LTTA cross 36.5; 2LTTA 35.5 (two-level is not always best).
- Table V: adapting 3 shallow attention modules gives 66.3, all modules 61.5.

## Limitations stated by the authors
- Shannon entropy does not suit all datasets and corruption types (Sec. IV-B); future work on other architectures.

## Limitations I see
- Requires knowing which modality is corrupted, which is the hard part in an unreliable-modality setting.
- The cross-modality-only variant explains most of the gain; the intra-level helps little or hurts.
- Hyperparameters (lambda, number of attention modules) chosen on the reported test benchmarks (Tables V, VII).
- No missing modality, no subject shift, no physiological data.

## Code and data
- No code link. Public datasets.

## Relations and conflicts
- Compared as a baseline in jia2025-multimodal2 (BiM-TTA); successor of READ (yang2024-testtime) in the same benchmark.
