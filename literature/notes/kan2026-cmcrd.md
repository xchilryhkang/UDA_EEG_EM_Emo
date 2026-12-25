# kan2026-cmcrd: CMCRD: Cross-Modal Contrastive Representation Distillation for Emotion Recognition

- Authors: Siyuan Kan, Huanyu Wu, Zhenyao Cui, Fan Huang, Xiaolong Xu, Dongrui Wu (HUST). Read from arXiv 2504.09221v1; venue as in papers.jsonl.
- Level A. Read: full text.
- Setting: cross-modal (privileged-information) learning; supervised, within-subject and LOSO cross-subject, **no domain adaptation**. Modalities: EEG (DE 62 x 5, 4-s windows) + EM (33 / 31 / 33 features). Missing modality: yes, by design (EM, or EEG, absent at test).

## Problem and assumptions
- Multimodal systems are costly to deploy; train with EEG + EM, test with one modality (Sec. 1).
- Paired labelled EEG + EM for all training subjects.

## Method (Sec. 3)
- Teacher: EM MLP trained with CE + minimum class confusion (MCC) to reduce inter-subject differences (Eq. 1-6).
- Student: EEG model (DNN, DGCNN or BiHDM) trained with CE + CMCRD loss: supervised contrastive distillation where pairs are positive only if the teacher classifies its sample correctly, weighted by teacher confidence (Eq. 7-15). The reverse direction (EEG-guided EM student) is also tested.

## Datasets, splits, metrics
- SEED, SEED-IV, SEED-V (paper says 20 SEED-V participants). Within-subject: first 9/16/10 trials train, last 6/8/5 test. Cross-subject: LOSO; the remaining subjects for training and validation (Sec. 4.2). Mean +/- std accuracy; BH-corrected paired t-tests.
- Baselines: CRD, KD, FitNet, NST, SP, RKD, PKT on each backbone.

## Key results
- Table 2 (cross-subject, EM-guided EEG student, accuracy %): DGCNN 80.41 (SEED), 62.04 (SEED-IV), 56.43 (SEED-V) (values confirmed by the full-model row of Table 7); DNN 78.38 / 60.08 / 52.64; BiHDM 85.81 / 69.92 / 61.87. EEG-only DNN 74.12 / 54.09 / 45.86; EEG-only BiHDM 81.51 / 68.33 / 57.14.
- Text: cross-subject gains over EEG-only of about 3.8 (SEED), 4.5 (SEED-IV), 6.8 (SEED-V) points; about 2 points over CRD.
- Table 5 (cross-subject, decision-fusion EEG + EM model, DNN / BiHDM): SEED 79.17 / 85.72; SEED-IV 73.85 / 68.59; SEED-V 67.27 / 68.66. The cross-modal student is close to or below the multimodal model.
- Table 7 ablation (DGCNN cross-subject): no module 76.66 / 56.15 / 54.03; all modules 80.41 / 62.04 / 56.43.

## Limitations stated by the authors
- Classification only (not regression); supervised only; **does not explicitly address individual differences, could be combined with domain adaptation** (Sec. 5).

## Limitations I see
- Hyperparameters (negative sample counts 21,000 / 25,000 / 17,000 in cross-subject; temperatures) fixed per dataset without a described selection procedure.
- PDF table text is ambiguous for the DGCNN EEG-only column; I report DGCNN only where Table 7 confirms it.
- EM absent for all test samples; no partial or noisy EM.

## Code and data
- Code: https://github.com/kssyyy/CMCRD. Public SEED datasets.

## Relations and conflicts
- Dongrui Wu group (key group in CLAUDE.md). Complements liu2025-multitosingle (subject-dependent) with a LOSO evaluation of EEG + EM privileged learning; neither adapts to the target subject.
- The authors' own stated limitation (no handling of individual differences; suggest DA) matches the scope of this project; recorded here as a stated limitation only.
