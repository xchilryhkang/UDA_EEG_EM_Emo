# li2026-calibrating: Calibrating Multimodal Test-Time Adaptation under Reliability and Availability Modality Shifts (AdaPGC)

- Authors: Jiangmeng Li, Jinglin Xu, Yi Li, Yumeng Liu, Jiahuan Zhou, Fanjiang Xu, Hui Xiong, Gang Hua. arXiv 2611.03232v1 (2 Nov 2026), journal extension of a conference paper (its ref. [44]).
- Level A. Read: full text.
- Setting: source-free online multimodal TTA. Modalities: audio + video (CAV-MAE backbone, as in READ). Unreliable modality: yes (corruption of one modality). Missing modality: yes (50-90% missing audio, video or both).

## Problem and assumptions
- Multimodal TTA must handle reliability shifts (modality present but corrupted) and availability shifts (modality absent, so the fused representation cannot be built) (Sec. 1, Fig. 1).
- Category-conditional Gaussian models, which work in unimodal TTA, can be extended across modality-specific and fused representations.
- Modality-complete test samples exist in the stream and are used to learn the joint Gaussian between modality-specific and fused features.

## Method (Sec. 3)
- Online category-conditional Gaussian models (class means, shared covariance, EMA updates using pseudo-labels) on each modality-specific representation and on the fused representation; their posteriors calibrate the source logits (fused-logit calibration).
- Reliability: disagreement between the per-modality probabilistic predictions identifies the less reliable modality; a contrastive rectification pulls its representation toward the reliable one.
- Availability: a joint Gaussian over (modality-specific, fused) features learned from complete samples gives a closed-form conditional mean of the missing fused representation from the observed modality ("recovery logits").
- Loss weights wc = 0.01, wg = 1; sensitivity in Fig. 3-4.

## Datasets, splits, metrics
- Kinetics50-C and VGGSound-C (15 video corruptions; audio corruptions), and Kinetics50 / VGGSound with missing rates 50-90% (missing audio, video, or both halves). Accuracy.
- Baselines: Tent, EATA, SAR, MMT, READ, ABPEM, SuMi, TSA, BriMPR.

## Key results
- Table I (Kinetics50-C, corrupted video, average over 15): AdaPGC 66.7 vs BriMPR 65.9, ABPEM 65.0, TSA 64.5, SuMi 63.9, READ 62.5, Source 59.9, Tent 59.4.
- Text: VGGSound-C corrupted audio average 37.5 vs 36.5 for the strongest competitor (Table III).
- Table IV (Kinetics50 missing): average 66.2 vs Source 64.9, ABPEM 65.3, SuMi 65.0, READ 64.4, Tent 65.1; 90% missing video 52.2 vs 50.5 source. Several multimodal TTA methods (READ, TSA, BriMPR) fall below the source model under missingness.
- Table VI ablation: fused-logit calibration adds 2.45 / 1.48 / 0.73 points on Video-C / Audio-C / Missing.

## Limitations stated by the authors
- None stated in the conclusion.

## Limitations I see
- Gains under missing modality are about +1.3 points over the source model on Kinetics50 (Table IV); multimodal TTA in general does little for availability shifts.
- Gaussian class models with a shared covariance assume roughly unimodal class clusters; pseudo-label-driven EMA can drift with few classes and imbalanced streams.
- Reliability inferred from cross-modal disagreement: the critique in mohapatra2026-sourcelearned (heterogeneous sensors disagree by design) applies.
- No physiological data; no cross-subject shift.

## Code and data
- Code promised at https://github.com/XuJinglinn/AdaPGC-plus. Public benchmarks.

## Relations and conflicts
- Uses the READ benchmark protocol (yang2024-testtime) and compares with SuMi (guo2025-smoothing), so numbers are directly comparable with those papers (Source 59.9 and READ 62.5 on Kinetics50-C video match yang2024-testtime).
- Joint-Gaussian recovery of missing fused features from modality-complete test samples parallels chen2026-testtime (nearest complete-sample anchors) and wu2026-aligning (complete-to-incomplete guidance).
- Under missingness, READ falls below the source model (Table IV), agreeing with ramazanova2025-test.
