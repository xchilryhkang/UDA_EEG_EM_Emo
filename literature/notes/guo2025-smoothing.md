# guo2025-smoothing: Smoothing the Shift: Towards Stable Test-Time Adaptation under Complex Multimodal Noises (SuMi)

- Authors: Zirun Guo, Tao Jin (Zhejiang U.). Venue: ICLR 2025 (arXiv 2503.02616).
- Level A. Read: full text (main paper; appendix not read).
- Setting: online multimodal "wild" TTA, source-free. Modalities: audio + video (CAV-MAE). Missing modality: yes (video missing, audio missing, and missing + corrupted mixes).

## Problem and assumptions
- Target streams mix "weak OOD" samples (one modality corrupted) and "strong OOD" samples (both corrupted, or one missing). Existing TTA, READ included, can fall below the source model on strong OOD (Sec. 1, Fig. 1).
- Pre-trained fusion model with unimodal heads available (unimodal entropies are used); BN/LN affine parameters are updated.

## Method (Sec. 3)
- IQR smoothing: keep samples whose fused representation lies within Q1 - 1.5 f(t) IQR and Q3 + 1.5 f(t) IQR, with f(t) = t / iter, so the admitted set grows from weak to strong OOD over time (Eq. 2-3).
- Unimodal assistance: keep samples with low multimodal entropy and not-too-low sum of unimodal entropies (samples that need both modalities) (Eq. 4).
- Mutual information sharing: KL between each unimodal prediction and the mean of its complementary unimodal and the multimodal prediction (Eq. 5-6); applied only in the first half of iterations for strong OOD.
- Loss: EATA-style entropy weighting exp(Ent0 - Ent) on the selected samples (Eq. 7-8).

## Datasets, splits, metrics
- Kinetics50-C and VGGSound-C from READ, plus four strong-OOD types: Both, Vmiss, Amiss, Mix (Sec. 4.1). Accuracy, mean +/- std over 5 seeds.
- Baselines: Tent, EATA, SAR, SoTTA, DeYO, CEMA, READ.

## Key results
- Table 1 (Kinetics50-C video corrupted, average): source 60.2; READ 63.5; SuMi 63.9.
- Table 2 (Kinetics50-C strong OOD, severity 5): source Both / Vmiss / Amiss / Mix = 30.8 / 27.9 / 44.5 / 16.9 (avg 30.0); SuMi 34.8 / 31.8 / 48.6 / 18.4 (avg 33.4). Most entropy-based baselines collapse well below the source on these columns (e.g., Mix 1.2 to 3.8).
- Table 4 (VGGSound-C strong OOD): source avg 15.6; SuMi 18.4 / 31.8 / 21.7 / 6.7 per type (avg 19.7).
- Ablation (Table 5, 50% strong OOD, severity 5): no component 31.7 (Kinetics) / 23.5 (VGGSound); IQR only 45.1 / 30.4; all three 52.0 / 35.1.
- The PDF text shifts table columns by one row; I took values that are consistent across row order and text.

## Limitations stated by the authors
- None explicit beyond the conclusion.

## Limitations I see
- Absolute accuracy under missing modality stays low (Kinetics Vmiss 31.8, VGGSound Mix 6.7): the method avoids collapse more than it recovers the missing information.
- Thresholds and smoothing coefficient differ per dataset (0.6 / 0.9), and the schedule needs the total number of iterations, which a true stream does not know.
- Missing modality is simulated on synthetic corruption benchmarks; no physiological data and no subject shift.

## Code and data
- Code: https://github.com/zrguo/SuMi.

## Relations and conflicts
- Builds on READ (yang2024-testtime) and reports that READ fails in strong OOD; READ numbers differ from READ's own paper because the source model and batch sizes differ.
- Uses EATA (niu2022-efficient) and SAR (niu2023-stable) sample selection ideas.
