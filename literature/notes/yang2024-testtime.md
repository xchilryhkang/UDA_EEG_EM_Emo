# yang2024-testtime: Test-Time Adaptation against Multi-Modal Reliability Bias (READ)

- Authors: Mouxing Yang, Yunfan Li, Changqing Zhang, Peng Hu, Xi Peng (Sichuan U., Tianjin U.). Venue: ICLR 2024.
- Level A. Read: full text (main paper; appendix not read).
- Setting: online multimodal TTA, source-free. Modalities: audio + video (CAV-MAE backbone). Missing modality: no; one modality is corrupted ("unreliable"), not absent.

## Problem and assumptions
- "Reliability bias": a shift inside one modality reduces its information, so fusion that treats modalities equally degrades; updating normalisation layers (Tent-style) does not fix it (Sec. 1, Fig. 1).
- Source model with attention-based fusion; target arrives in mini-batches (64), one epoch, online.

## Method (Sec. 3)
- Self-adaptive attention fusion (SAF): update only the Q/K/V projections of the cross-modal fusion layer at test time (Eq. 3-5); LN kept static by default.
- Confidence-aware loss L_ra = (1/B) sum p_i log(e^gamma / p_i) on max-softmax p_i: amplifies gradients for confident predictions (p > gamma) and reverses them for low-confidence ones; gamma = e^-1 fixed (Eq. 6). Plus a class-balance negative-entropy term (Eq. 7).

## Datasets, splits, metrics
- New benchmarks Kinetics50-C and VGGSound-C: 15 video corruptions and 6 audio corruptions, 5 severities (Sec. 4.1). Accuracy, mean of 5 seeds.
- Baselines: Tent, MM-TTA, EATA, SAR, on late fusion and attention fusion sources.

## Key results
- Table 1 (Kinetics50-C, video corrupted, severity 5, average): attention-fusion source 59.9; Tent 59.4; EATA 60.1; SAR 59.8; READ 62.5.
- Table 2 (audio corrupted, average): Kinetics50-C READ 71.1 vs source 69.3; VGGSound-C READ 32.4 vs source 25.6, EATA 29.4, SAR 20.1, Tent 4.5 (collapse).
- Table 3 (VGGSound-C, video corrupted, average): READ 56.9 vs source 56.0.
- Ablation (Table 4, video fog / audio traffic): Tent with SAF 22.7 / 69.0; READ loss with LN and vanilla attention 50.9 / 67.4; READ default 57.4 / 69.0.

## Limitations stated by the authors
- Future work on more specific multimodal TTA problems and applications (Sec. 5).

## Limitations I see
- Shift is synthetic corruption on one modality of a large pre-trained audio-visual model; there is no subject shift and no physiological signal.
- Gains are small when the corrupted modality is not dominant (e.g., VGGSound-C video: +0.9).
- Assumes the fusion layer is attention over token sequences; EEG + EM models using feature concatenation would need a token design.
- Modality fully missing is not considered.

## Code and data
- Code and benchmarks: https://github.com/XLearning-SCU/2024-ICLR-READ.

## Relations and conflicts
- Standard reference for "unreliable modality" multimodal TTA (scope area 5). Compares with EATA (niu2022-efficient), SAR (niu2023-stable), Tent, MM-TTA.
