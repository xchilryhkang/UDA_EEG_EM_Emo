# bingtao2025-prodg: ProDG: A proxy-domain-guiding strategy for multi-source-free domain adaptation in EEG emotion recognition

- Authors: Bingtao Zhou, Mian Xiang, Qian Ning. Venue: Knowledge-Based Systems 329 (2025) 114318. DOI 10.1016/j.knosys.2025.114318
- Level A. Read: full text.
- Setting: multi-source-free DA (MSFDA): one source model per source subject; only models + unlabelled target data at adaptation. Modality: EEG only (DE features). Missing modality: no.

## Problem and assumptions
- Cross-subject EEG emotion recognition with source data unavailable for privacy; existing MSFDA (DECISION, DATE) fuse source models with weights and ignore cross-source complementarity (Sec. 1).
- Core assumption ("ProG theory", Sec. 3.3): higher-confidence source-model predictions lie closer to the target distribution (KL argument under an epsilon-calibration assumption, Eq. 1-5).
- Target data processed as a whole dataset each epoch (offline, transductive).

## Method
- N = number of source subjects (14 for SEED/SEED-IV, 31 for DEAP) independent MLP models; feature extractor and classifier per source, classifier frozen at adaptation (Algorithm 1).
- PrMI: for each target sample pick the prediction of the most confident source model; this set is the proxy domain; each source model maximises mutual information with the proxy predictions (Eq. 6-9).
- PrPL: SHOT-style k-means pseudo-labels per source model; confidence from relative distance to the nearest vs second-nearest centroid; replace a pseudo-label with the label from the most confident other source when confidence is higher (Eq. 10-15).
- Plus information maximisation (entropy + diversity) (Eq. 16-17). Total loss Eq. 18, weights 1, 1, 1, 10 and threshold 0.6.
- Inference: instance-level ensemble choosing the most confident source model per sample (Eq. 19); faster variant uses one selected source model (Table 8).

## Datasets, splits, metrics
- SEED (3 classes), SEED-IV (4 classes), DEAP (valence, binary, threshold 5). LOSO: one target subject, all others as separate sources (Sec. 4.3).
- DE features in 5 bands, 1-s non-overlapping segments; 310-d (SEED/SEED-IV) and 160-d (DEAP). Sessions used for SEED/SEED-IV are not stated.
- Accuracy, mean of 3 seeds. Source models: 9:1 train/val split of source data, best-val epoch selected (Sec. 4.3).
- Baselines re-implemented: DAN, DANN, SHOT, BMD (soft-vote ensemble), DECISION, DATE.

## Key results
- Tables 3-5 (average accuracy %):

| Method | SEED | SEED-IV | DEAP |
|---|---:|---:|---:|
| Source (ensemble) | 68.1 | 50.1 | 49.0 |
| DAN | 76.1 | 56.7 | 58.0 |
| DANN | 77.1 | 58.4 | 56.4 |
| SHOT | 76.6 | 60.3 | 60.0 |
| BMD | 77.2 | 57.5 | 59.3 |
| DECISION | 80.5 | 62.3 | 61.2 |
| DATE | 81.4 | 63.1 | 62.5 |
| ProDG | 85.9 | 70.4 | 65.1 |

- Table 6 std over subjects: 85.9 +/- 5.3 (SEED), 70.4 +/- 8.2 (SEED-IV), 65.1 +/- 5.2 (DEAP). Privacy-preserving prior work: MSDT 76.3 (SEED), TAS-Net 63.1 (SEED). Best non-private cited: LGDAAN-Nets 89.1 (SEED), PR-PL 74.9 (SEED-IV).
- Ablation (Table 7, SEED / SEED-IV): full 85.9 / 70.4; w/o proxy loss 83.9 / 64.5; w/o supervised loss 84.2 / 65.2; w/o entropy+diversity 81.3 / 62.1; w/o pseudo-label correction 83.0 / 65.2.
- Single selected source model: 85.2 / 69.1 with inference 0.12 ms vs 1.7 ms (Table 8).

## Limitations stated by the authors
- Strong reliance on single-source information maximisation (largest ablation drop); future work on better single-source adaptation and on proxy-domain construction (Sec. 5.5). Ensemble inference cost grows with number of sources (Sec. 5.4).

## Limitations I see
- Abstract says 65.3% on DEAP; Tables 5 and 6 give 65.1%. Table 6 lists source-model SEED accuracy 70.4, while Table 3 gives 68.1.
- Hyperparameter sensitivity (Fig. 5-7) is reported as accuracy on SEED/SEED-IV target subjects; no target-free model selection is described, so the chosen weights and threshold may be tuned on test subjects.
- Requires storing and running one model per source subject (14-31 models), and offline access to the whole target set.
- Baselines re-implemented by the authors with the same MLP; no comparison with EEG-specific SFDA by others (e.g., Imtiaz and Khan).
- Theory assumes calibration of source models; no calibration measurement is shown.

## Code and data
- Code URL given (github.com/Zhoubingtao/A-Proxy-Domain-Guiding-Strategy-for-Multi-Source-Free-Domain-Adaptation-in-EEG-Emotion-Recognition). Public datasets.

## Relations and conflicts
- Cited and compared by xiao2026-sourcefree (cross-dataset: ProDG 61.6 / 66.2 in their Table 1, a different protocol).
- EEG only; SEED-IV eye-movement features are available but not used.
