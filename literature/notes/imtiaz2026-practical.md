# imtiaz2026-practical: Towards Practical Emotion Recognition: An Unsupervised Source-Free Approach for EEG Domain Adaptation

- Authors: Md Niaz Imtiaz, Naimul Khan (Toronto Metropolitan University). Read from arXiv 2504.03707v2 (22 Jul 2026); venue as in papers.jsonl.
- Level A (main seed per human Q3). Read: full text.
- Setting: SF-UDA, single source dataset to target dataset (cross-dataset). Modality: EEG only (PSD features). Missing modality: no.

## Problem and assumptions
- Cross-dataset EEG emotion recognition where source data cannot be kept at adaptation (privacy, on-device constraints) (Sec. 1).
- Assumes all unlabelled target data are available for offline adaptation; the pretrained model has a feature extractor and two parallel classifiers (from their earlier UDA work [22]).
- Claims to be the first SF-UDA for EEG emotion recognition (Sec. 1). This conflicts with wang2025-contrastive (UMUAI, published Jan 2025) and with ProDG (KBS 2025), both earlier EEG-emotion SFDA papers; neither is cited.

## Method (Sec. 3)
- Pre-training on source with group-DRO weighted CE + classifier discrepancy loss (Eq. 1).
- Computation stage: SHOT-style soft-weighted target centroids (Eq. 2-3) and mean classifier discrepancy (Eq. 4).
- DLAR: nearest-centroid pseudo-labels + CE (Eq. 5-6) and classifier-discrepancy loss on confident samples (discrepancy < mean and entropy < batch mean) (Eq. 7-11); centroids updated each epoch.
- LCL: k-NN in feature space and in softmax space; common neighbours pushed to agree (Eq. 12-15); k = 5.
- Inference: PC-TTA, i.e., test-time augmentation (Gaussian noise, resampling) only for uncertain samples with high discrepancy, then voting (Sec. 3.1.4).

## Datasets, splits, metrics
- DEAP, SEED, DREAMER; cross-dataset both directions; 32 common channels (14 for DREAMER); 2-s windows, 1-s overlap; PSD in 5 bands, scaled to [-1, 1] (Sec. 3.2, 4.1).
- Binary valence (SEED neutral removed; DEAP threshold 4.5; DREAMER threshold 3) and 3-class.
- Accuracy, per-subject boxplots, paired t-tests; sensitivity, PPV, F1.
- Baselines re-implemented: Ragab et al. (MAPU), Zhao et al. (U-TrBoosting), Ahmed et al., Du et al.

## Key results
- Table 1 (binary, accuracy %): SEED to DEAP: proposed 58.99 vs Ragab 53.55, Zhao 53.17, Ahmed 51.71, Du 48.74. DEAP to SEED: 65.84 vs Zhao 61.98, Ahmed 61.33, Ragab 59.57, Du 56.45 (text confirms margins 5.44 and 3.86).
- Table 2 (3-class): 51.50 (SEED to DEAP), 57.37 (DEAP to SEED).
- Table 3 (DREAMER target): binary 67.08 (from SEED), 58.87 (from DEAP); 3-class 59.44 and 53.83.
- Table 5 (SEED to DEAP / DEAP to SEED): no adaptation 48.66 / 54.24; SF-UDA 58.99 / 65.84; their UDA with source data 59.68 / 67.44; 10% target labels 61.52 / 66.93; fully supervised fine-tuning 65.09 / 70.87.
- Ablation (Table 6, PSD): no adaptation 48.66 / 54.24; without LCL 54.02 / 60.82; without DLAR 55.50 / 62.64; full 58.99 / 65.84.
- Table 12: added Gaussian, powerline, drift noise changes accuracy by at most 0.05 points.

## Limitations stated by the authors
- Weak negative-class detection on DEAP from class imbalance; neutral class hard; DEAP more diverse than SEED; music-video vs film-clip stimuli lower transfer (Sec. 4.2.5).
- Future: more datasets, better pseudo-labels, multiple targets, continuous labels, other uncertainty measures.

## Limitations I see
- Cross-dataset only; no cross-subject (within SEED) evaluation, so it is not directly comparable with LOSO SFDA papers (ProDG, CSSL).
- It is unclear whether the target samples used for adaptation and for testing are disjoint (transductive evaluation is likely).
- k = 5 and pseudo-label choices are selected by target-domain accuracy (Tables 9-10); Fig. 7 uses a held-out labelled target set. No target-free model selection.
- The noise robustness result (Table 12, near zero change for sigma up to 0.9) is implausibly flat; the paper does not say at which stage or scale the noise is added, so I do not take it as evidence of robustness.
- Single modality; no eye movement despite SEED having no EM and SEED-IV/V having it (SEED used here is the original 3-class SEED).

## Code and data
- Code: https://github.com/RyersonMultimediaLab/EmotionRecognitionSF-UDA. Public datasets.

## Relations and conflicts
- Companion: imtiaz2026-enhanced (same group). Earlier UDA version: imtiaz2024-enhanced (related, Q3).
- "First SF-UDA for EEG emotion" claim conflicts with wang2025-contrastive and bingtao2025-prodg (both EEG-emotion SFDA, LOSO).
