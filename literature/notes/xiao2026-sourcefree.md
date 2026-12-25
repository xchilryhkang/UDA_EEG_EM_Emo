# xiao2026-sourcefree: Source-Free Domain Adaptation for EEG Emotion Recognition via Multi-Granularity Contrastive Learning (MGCL-SFDA)

- Venue: ICIC 2026, LNCS 16654, pp. 50-61 (Springer, 2027). DOI 10.1007/978-981-92-3432-5_5
- Level A. Read: full text (chapter = PDF pages 71-82 of `pdfs/xiao2026-sourcefree.pdf`, which is the whole volume).
- Setting: SFDA, single source. Modality: EEG only (no eye movement). Missing modality: no.

## Problem and assumptions
- Cross-subject EEG shift; raw source data unavailable at adaptation (privacy). Noisy EEG makes pseudo-labels accumulate errors (Sec. 1).
- Assumes the source model AND source class prototypes (mean source feature per class, Eq. 5) are available at adaptation. So the setting releases source statistics, not only the model (Sec. 3.1, 3.4).

## Method
- Lightweight temporal conv + self-attention encoder on raw EEG (Sec. 3.3).
- Pseudo-labels by argmax; dynamic confidence threshold rising linearly over iterations (Eq. 9-10).
- Three contrastive losses on high-confidence target samples: instance (two augmentations), class (target pseudo-label centroids), prototype (pull to fixed source prototypes) (Eq. 11-16).
- Local manifold regularization over k-NN pairs that share a high-confidence pseudo-label (Eq. 17).
- Stage-wise training: first only target prediction distribution, then the full loss (Sec. 3.8).

## Datasets, splits, metrics
- DEAP and SEED; cross-dataset only (SEED to DEAP, DEAP to SEED, as read from Table 1 columns). Resampled to 128 Hz and interpolated to a common 64-channel 10-10 layout (Sec. 4.1).
- Metric: accuracy (%). Label harmonisation between DEAP (valence-arousal) and SEED (3 classes) not described.
- Hyperparameters: Adam, lr 1e-3, batch 64, temperature 0.07, loss weights 0.5/0.8/1.0/0.1 (Sec. 4.2).

## Key results (Table 1, accuracy %)
| Method | SEED to DEAP | DEAP to SEED | Avg |
|---|---:|---:|---:|
| Source only | 50.4 | 55.8 | 53.1 |
| SPDIM | 59.5 | 64.9 | 62.2 |
| ProDG | 61.6 | 66.2 | 63.9 |
| DAPLP (UDA, uses source data) | 66.3 | 70.7 | 68.5 |
| MGCL-SFDA | 65.8 | 71.9 | 68.9 |
- Ablation (Table 2, average accuracy): without prototype loss 64.7, without class loss 65.6, without instance loss 66.2, without manifold 67.3, full 68.9.

## Limitations stated by the authors
- Future work: more reliable pseudo-label generation; online or continual adaptation (Sec. 5).

## Limitations I see
- Title and conclusion say cross-subject, but all reported experiments are cross-dataset (two directions). No cross-subject (LOSO) result on SEED is reported.
- No variance, no number of runs, no per-subject results; window length and label mapping between datasets not given.
- Source prototypes are carried to the target side, a weaker privacy assumption than model-only SFDA.
- Text mentions SHOT/NRC in the t-SNE figure (Sec. 4.6) but neither appears in Table 1.
- Short paper (12 pages); hyperparameter selection procedure not described (no mention of a validation split).

## Code and data
- No code link in the paper. Public datasets (DEAP, SEED).

## Relations and conflicts
- Compares against ProDG (bingtao2025-prodg) and SPDIM (li2025-spdim). No eye-movement modality and no comparison with Imtiaz and Khan (imtiaz2026-practical, imtiaz2026-enhanced).
- Confirms that this EEG-emotion SFDA paper is EEG-only.
