# li2026-joint: Joint learning across multi-source datasets for multi-modal emotion recognition under missing modalities (DGCDLNet)

- Authors: Zhencheng Li, Sheng-hua Zhong, Yimin Wen, Chen Li, Chi-Man Vong, Chuangquan Chen. Venue: Journal of Computational Design and Engineering 13(3):84-96, 2026 (DOI 10.1093/jcde/qwag005).
- Level A. Read: full text.
- Setting: supervised cross-subject LOSO with multi-dataset joint training; **missing EEG (not EM)** in training; test with EM only (main) or EM + partial / full EEG. No target adaptation. Modalities: EEG (DE 310) + EM (33 / 31 / 33).

## Problem and assumptions
- EEG is the unstable, costly modality; eye-tracking glasses are easy, so EM is assumed complete and EEG partly missing across several datasets (Sec. 1).
- All SEED-family datasets share devices; their labels can be mapped to coarse negative / neutral / positive (Sec. 3.2.3).

## Method (Sec. 2)
- Feature reconstruction: MLP generator from EM features plus a learnable adjustment factor to EEG features, trained with MSE on complete pairs and a GRL discriminator between real and generated EEG features (Eq. 1-6).
- Dual-stream attention fusion: multi-view element-wise product with instance attention, plus a cross-modal Transformer with EM as query and EEG as key/value (Eq. 7-13).
- Cross-dataset learning: coarse-grained extractor with a dataset discriminator (GRL) and coarse 3-class head over all datasets, plus a fine-grained head for the target-task dataset; features summed (Eq. 14-22). Five weighted losses (Eq. 23).

## Datasets, splits, metrics
- SEED (12 subjects with EM, 4-s windows, 842 samples per session), SEED-IV (15), SEED-V (16). LOSO: all sessions of one subject held out; the other subjects of the target dataset plus all of the other two datasets are used for training (Table 1). Per-subject z-score. Mean +/- std accuracy.
- Baselines (trained on the target dataset only): EM-only baseline, CGANs, VigilanceNet, MoMKE, CM-ARR.

## Key results
- Table 2 (test with EM only; train with 100% EM and 50 / 70 / 90% EEG): DGCDLNet-90 74.33 (SEED), 70.21 (SEED-IV), 75.77 (SEED-V); DGCDLNet-50 74.12 / 69.48 / 74.24. EM-only baseline 71.00 / 65.58 / 65.84; best baseline CM-ARR 72.64 / 69.01 / 72.51 (MoMKE 73.59 on SEED).
- Table 3 ablation (DGCDLNet-90): without dual-stream attention 71.49 / 68.15 / 71.50 is the largest drop; other removals cost under 1.2 points.

## Limitations stated by the authors
- Conclusion only restates contributions; no explicit limitations.

## Limitations I see
- Hyperparameters are tuned per target dataset ("need to be adjusted to achieve better classification performance", Table 1) and the best epoch is reported from test curves (Fig. 2: "peak accuracies are attained at the 20th, 175th, and 167th epochs"); no validation split is described, so results likely include test-set selection.
- Comparison is not like-for-like: DGCDLNet uses two extra datasets, baselines use only the target dataset (Sec. 3.3).
- Missing modality is EEG, the reverse of the EM-missing scenario in this project; the target subject is never adapted.
- Gains over CM-ARR are 0.5-3.3 points with std 7-14.

## Code and data
- No code link; data from the BCMI SEED pages.

## Relations and conflicts
- Uses the same SEED-family EEG + EM features as kan2026-cmcrd and wu2026-aligning but assumes the opposite missing modality (EEG missing, EM reliable). This conflicts in premise with papers that treat EM as the fragile modality (wu2026-aligning, liu2025-multitosingle intro).
