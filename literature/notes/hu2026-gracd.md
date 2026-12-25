# hu2026-gracd: GRACD: Group-wise reliability-aware cross-modal distillation for eye-movement emotion recognition

- Authors: Yanxiang Hu, Jiaohong Li, Zixu Zhao, Liang Wan (Guizhou University). Journal of King Saud University - Computer and Information Sciences 38:1057 (2026), DOI 10.1007/s44443-026-01477-w.
- Level A. Read: full text.
- Setting: cross-modal privileged learning. EEG teacher, EM-only student at inference. LOSO "domain generalization" (no target data in training). Modalities: EEG (DE 5 x 62) + EM (31 / 33). Missing modality: EEG absent at test by design (the reverse of this project's missing-EM case).

## Problem and assumptions
- Cross-modal methods treat EM as one block, ignoring that EM feature groups (pupil, dispersion, fixation, saccade, event) differ in discriminative power and noise, and that reliability varies per sample (Sec. 1).
- Sample-wise reliability can be proxied by a learned heteroscedastic log-variance per group (Kendall and Gal style).

## Method (Sec. 3)
- Frozen EEG teacher (CCNN or BiHDM) pretrained with a heteroscedastic loss, giving logits and log-variance.
- EM student: five group branches (two-layer MLP each) with a class head and a log-variance head; heteroscedastic CE per group (Eq. 3-6).
- Reliability gate per (sample, group): compares the teacher's and the group's log-variances, each standardised with training-fold statistics; the gate scales KD from teacher to that group (Eq. 10-13).
- Inference: group predictions fused with weights from raw predicted variance (Eq. 15-17). Distillation warm-up: zero for 15 epochs, then linear ramp.

## Datasets, splits, metrics
- SEED-IV (15 subjects) and SEED-V (16). LOSO-DG. Session-wise standardisation using the statistics of each session, test sessions included, without labels (Sec. 4.1). Teacher 100 epochs, student 50 epochs, fixed. Accuracy and macro-F1; Wilcoxon signed-rank with correction (Table 4).
- Baselines reproduced with the same student: KD, DKD, Logit-Std, SP, RKD, PKT (Table 3); external numbers in Table 5.

## Key results
- Table 3 (BiHDM teacher, EM only at test): GRACD 73.54 (SEED-IV), 72.48 (SEED-V); EM-Group student without teacher 68.52 / 66.89; EEG teacher alone 67.08 / 58.77. With CCNN teacher: GRACD 70.27 / 69.17 (RKD 70.13 on SEED-V is higher).
- Table 6 ablation (BiHDM): EM-Base (no groups) 66.13 / 63.31; physiological groups + reliability fusion 68.52 / 66.89; full GRACD 73.54 / 72.48. Random grouping makes the weighting rule inert (text).
- Table 5: CMCRD 72.34 (SEED-IV), 69.47 (SEED-V); DGCDLNet-90 70.21 (SEED-IV) under EM-only inference.
- Table 9: replacing variance with entropy or confidence as the reliability score lowers accuracy by 1.6-2.5 points.
- Under LOSO, the EEG teacher is weaker than the EM student; under subject-dependent splits the order reverses (teacher 72.83 / 74.15 vs student 70.45 / 67.28) (Sec. 4.6).

## Limitations stated by the authors
- Gains over PKT and RKD with the CCNN teacher are not significant after correction (Sec. 4.3.1). The encoder is a light MLP over 31-33 hand-crafted features (Sec. 5).

## Limitations I see
- Session-wise standardisation uses test-session statistics (transductive, as in shi2026-contextaware).
- No validation split is described; fixed epoch counts.
- Reliability of the test-time fusion is not checked under corrupted or missing EM groups, which is the obvious use case for group-wise reliability.
- No target adaptation.

## Code and data
- No code link found in the text. Public SEED-IV / SEED-V.

## Relations and conflicts
- Builds on kan2026-cmcrd (CMCRD) and compares with li2026-joint (DGCDLNet).
- Its finding that EEG transfers worse across subjects than EM (LOSO teacher < student) conflicts with the premise of EEG-centred papers that treat EM as the auxiliary, less reliable modality (wu2026-aligning, shi2026-contextaware). This matters for any method that trusts EEG pseudo-labels over EM in a new subject.
- Group-wise, sample-wise reliability estimation for EM is directly relevant evidence for the "unreliable EM" part of the project topic.
