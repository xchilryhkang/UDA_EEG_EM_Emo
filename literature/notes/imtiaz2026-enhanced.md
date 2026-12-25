# imtiaz2026-enhanced: An Enhanced Source-Free Unsupervised Domain Adaptation Framework for Cross-Dataset EEG Emotion Recognition via Predictive Coding and Test-Time Training

- Authors: Md Niaz Imtiaz, Naimul Khan. arXiv 2606.28202v1 (preprint, 26 Jun 2026).
- Level A. Read: full text.
- Setting: SF-UDA (cross-dataset) followed by test-time training at inference. Modality: EEG only (PSD). Missing modality: no.

## Problem and assumptions
- Same problem as imtiaz2026-practical (their [21]): cross-dataset EEG emotion recognition without source data; adds more stable adaptation and test-time refinement (Sec. 1).
- Offline access to all unlabelled target data for adaptation, then mini-batch test-time training.

## Method (Sec. 3)
- New encoder: learnable input normalisation, axis-wise attention gating, Conv2D and multiscale blocks on the 32 x 5 PSD matrix; reconstructor head; two classifiers.
- Pre-training on labelled source: CE + classifier discrepancy + predictive-coding loss that predicts the next segment's PSD (Eq. 1-3). The text calls the predictive coding "self-supervised ... without labeled data", but the pre-training objective still includes the supervised CE term.
- MLAR (replaces DLAR): nearest-centroid pseudo-labels kept only when they agree with the classifier and confidence >= 0.8; CE + JS classifier discrepancy + entropy + class-balance terms (Eq. 6-12). LCL as in [21].
- Test-time training: per batch, samples above the median of both reconstruction error and entropy are "uncertain"; only normalisation and attention-gate parameters are updated with entropy + reconstruction loss (Eq. 13-19).

## Datasets, splits, metrics
- DEAP, SEED, DREAMER cross-dataset; same preprocessing and label rules as imtiaz2026-practical (2-s windows, 1-s overlap, PSD, 32 or 14 channels; binary and 3-class).
- Accuracy, PPV/Se/F1, paired t-tests. Baselines (Ahmed, Du, Ragab/MAPU, Zhao) have exactly the same numbers as in imtiaz2026-practical, so they appear to be carried over, not re-run.

## Key results
- Table 1 (binary accuracy %): SEED to DEAP 61.38 (previous 58.99); DEAP to SEED 69.56 (previous 65.84).
- Table 2 (3-class): SEED to DEAP 53.87 (previous 51.50); DEAP to SEED 57.08 (previous 57.37, i.e., lower).
- Table 3 (DREAMER target): binary 68.90 (from SEED), 63.03 (from DEAP); 3-class 62.67, 56.24.
- Ablation (Table 5, PSD): no adaptation 51.28 / 57.00; without MLAR 57.09 / 63.96; without TTT 57.33 / 64.15; full 61.38 / 69.56.
- Predictive coding (Table 7a): none 56.30 / 62.37; pre-training only 59.68 / 67.41; TTT only 57.39 / 66.06; both 61.38 / 69.56.
- TTT parameters (Table 7b): norm + attention 61.38 / 69.56; full model 60.13 / 69.73 at about twice the time.

## Limitations stated by the authors
- Future work: continual and lifelong adaptation; other physiological signals (ECG, EMG) and multimodal EEG fusion (Sec. 5).

## Limitations I see
- Cross-dataset only; no LOSO cross-subject results; no comparison with ProDG, CSSL or MGCL-SFDA.
- No-adaptation accuracy differs from the earlier paper (51.28 vs 48.66 on SEED to DEAP) because the backbone changed, so part of the gain may come from the new encoder rather than the adaptation.
- Gating thresholds, confidence 0.8 and all loss weights fixed without a stated target-free selection procedure.
- TTT gating uses batch medians, so half of each batch is always labelled uncertain whatever the actual shift.
- Single modality; multimodal fusion named only as future work.

## Code and data
- No code link in this preprint. Public datasets.

## Relations and conflicts
- Direct successor of imtiaz2026-practical. Both are EEG-only, cross-dataset; neither uses eye movement or handles missing modalities.
