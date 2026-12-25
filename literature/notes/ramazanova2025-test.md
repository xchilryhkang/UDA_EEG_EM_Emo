# ramazanova2025-test: Test-Time Adaptation for Combating Missing Modalities in Egocentric Videos (MiDl)

- Authors: Merey Ramazanova, Alejandro Pardo, Bernard Ghanem, Motasem Alfarra (KAUST). Venue: ICLR 2025 (arXiv 2404.15161v2).
- Level A. Read: full text (main paper; appendix not read).
- Setting: online TTA for missing modality, source-free. Modalities: audio + video (egocentric). Missing modality: yes (dominant modality dropped at rate 0-100%; zero-filled input).

## Problem and assumptions
- Frames missing modality as a test-time distribution shift; avoid retraining (Sec. 1, 3.1).
- Any pretrained multimodal model; test stream mixes complete and incomplete samples with probabilities P = {pA, pV, pAV}; online protocol: predict then adapt (Sec. 3.2).
- Adaptation happens only on samples with complete modalities; for incomplete samples the latest model just predicts (Sec. 4). Requires the stream to contain complete samples (pAV > 0) for any gain.

## Method (Sec. 4)
- Minimise mutual information between prediction and available-modality type: three forward passes (A, V, AV) per complete sample; L_MI = mean entropy minus entropy of the mean prediction (Eq. 2).
- Self-distillation: KL between adapted and frozen original model on complete input.
- Cost: 3 forward passes of f_t + 1 of f_0 + 1 backward (about 5x compute, 2x latency).

## Datasets, splits, metrics
- Epic-Kitchens (validation, 9668 clips; video dropped) and Epic-Sounds (8045; audio dropped); Ego4D-AR for warm-up. Action accuracy; missing rates 0, 25, 50, 75, 100%.
- Backbone MBT (also vanilla self-attention, Omnivore). Baselines: SHOT, Tent, ETA.

## Key results
- Table 1 (Epic-Kitchens, missing 25/50/75%): baseline 55.5 / 46.8 / 37.9; MiDl 58.4 / 52.4 / 46.4; Tent 54.0 / 39.2 / 24.2; ETA 51.3 / 33.7 / 20.6; SHOT 55.9 / 47.9 / 40.6. Unimodal audio model 40.0.
- Table 1 (Epic-Sounds, same rates): baseline 45.6 / 37.1 / 28.3; MiDl 46.8 / 38.8 / 29.8.
- Table 2 long-term adaptation (extra unlabelled complete training clips first): 100% missing Epic-Kitchens 29.5 to 41.4; Epic-Sounds 19.5 to 26.0.
- Table 6 ablation (Epic-Kitchens 75%): MI only 45.9, KL only 37.9 (no change), both 46.4; MI only drops to 53.5 at 0% missing.

## Limitations stated by the authors
- Extra compute (Sec. 6.5).

## Limitations I see
- No gain at 100% missing without extra data; the method needs complete-modality samples from the same distribution to adapt.
- Missing modality is the only shift; no domain shift between training and test subjects/environments, apart from the Ego4D warm-up.
- Zero-filling as the missing representation is assumed to match what the model saw; models trained without zero inputs may behave differently.
- Hyperparameter choice on validation sets that are also the reported evaluation sets (official test labels not used).

## Code and data
- Code linked in the paper ("Our code is available in this repo"; URL not in extracted text). Public datasets.

## Relations and conflicts
- The first TTA method designed for missing modality (claim). Compared in guo2025-smoothing setting only indirectly (SuMi does not compare with MiDl).
- Relevant to the project's "EM missing in target" case, but on video/audio with no subject shift.
