# wang2026-ufama: UF-AMA: A unified framework for cross-domain emotion recognition via adaptive multimodal alignment

- Authors: Zheng Wang, Shuo Wang, Junhong Wang (USTC). arXiv 2606.00170v1 (29 May 2026), preprint submitted to Elsevier.
- Level A. Read: full text.
- Setting: cross-subject (LOSO) and cross-session (leave-one-session-out) **UDA, not source-free**: source labels and unlabelled target data are used jointly in training. Modalities: EEG (DE, 62 x 5) + EM statistics. Missing modality: no explicit missing; "low-quality" modality per target sample handled by confidence screening.

## Problem and assumptions
- Existing multimodal DA aligns mostly the global fused feature and ignores modality-specific shift and target modality quality; noisy modalities corrupt pseudo-labels (Sec. 1).
- Modality quality is proxied by the max softmax confidence of each modality branch.

## Method (Sec. 2)
- Transformer encoder per modality + bidirectional multi-head cross-attention fusion; CE heads on EEG, EM and fused features, plus a pairwise BCE compactness loss on source (Eq. 2-8).
- Coarse alignment: MK-MMD between source and target on local (per-modality) and global (fused) features (Eq. 9-10).
- Confidence-based screening: rank all (sample, modality) confidences, keep the top rho = 50%. Samples where both modalities pass and agree get CE on the fused head with the agreed pseudo-label (global consistency). Samples where both pass but disagree are discarded. Samples where only one modality passes get cross-modal distillation from the confident modality to the other, gated by tau = 0.9 and requiring agreement with the fused prediction (Eq. 11-13).
- Weight of the consistency loss changes with the source CE value (Eq. 15).

## Datasets, splits, metrics
- SEED (12 subjects with EM) and SEED-IV (15). Cross-subject: LOSO, target subject's data used as unlabelled target in training and as the test set. Cross-session: leave-one-session-out over all subjects. 400 epochs, Adam 5e-4, batch 32 (Table 2). Accuracy +/- std; repeated seeds (Fig. 4-5).

## Key results
- Table 3 (SEED): cross-subject 94.53 +/- 7.11; cross-session 92.39 +/- 2.00 (PR-PL 93.18 is higher cross-session). Baselines include LAFDA-Net 91.70, SDC-Net 91.85, FMLAN 90.96.
- Table 6 (SEED-IV): cross-subject 92.73 +/- 7.27; cross-session 77.24 +/- 4.81 (FMLAN 78.78 is higher). Baselines: CSMM 89.82, LAFDA-Net 89.85, CFDA-CSF 87.40, MMDA 85.54.
- Table 7 ablation (cross-subject): Model 1 (fusion network, source only) 91.85 (SEED) / 91.29 (SEED-IV); + BCE 92.04 / 90.41; + MMD 93.79 / 92.40; + consistency 93.41 / 92.41; + screening 94.48 / 91.76; full 94.53 / 92.73.

## Limitations stated by the authors
- None explicit. Text notes the screening module lowered SEED-IV accuracy (may discard representative target samples) (Sec. 3.5).

## Limitations I see
- No validation set or model-selection rule is described; models are trained for a fixed 400 epochs and evaluated on the same target data used for adaptation; confusion matrices are shown "under the best-performing seed" (Fig. 6).
- The source-only fusion network already reaches 91.29% on SEED-IV cross-subject (Table 7), far above the strict-protocol numbers in shi2026-contextaware (about 70-76% with EM) and LibEMER (cited there). The gains from all adaptation modules are only +2.7 (SEED) and +1.4 (SEED-IV) points with std about 7. Protocol differences (feature smoothing, normalisation) are not stated, so the absolute numbers are hard to compare.
- Baseline numbers appear to come from the original papers (protocols may differ).
- Robustness to missing or corrupted EM is claimed (Sec. 3.5: "even in the presence of noise") but never tested with corrupted or missing EM.
- Confidence is used as the quality signal; overconfident wrong modalities are not handled.

## Code and data
- Code: https://github.com/BetterCoderLab/UF-AMA. Public SEED / SEED-IV.

## Relations and conflicts
- Closest UDA analogue of modality-quality-aware pseudo-labelling for EEG + EM; needs source data during adaptation (not SFDA).
- Absolute accuracies conflict with shi2026-contextaware's strict-protocol numbers (see above).
- Baselines overlap with wu2026-aligning, zhu2025-multimodal (CSMM), jimenezguarneros2025-multimodal2 (CFDA-CSF / MMDA family).
