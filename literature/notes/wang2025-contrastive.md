# wang2025-contrastive: A contrastive self-supervised learning method for source-free EEG emotion recognition (CSSL)

- Venue: User Modeling and User-Adapted Interaction 35:4 (2025). DOI 10.1007/s11257-024-09424-y. Received March 2023.
- Level A. Read: full text.
- Setting: SFDA (SFUDA), multi-subject source pooled into one model; target = one held-out subject. Modality: EEG only (DE features). Missing modality: no.

## Problem and assumptions
- Cross-subject EEG emotion recognition when labelled source data cannot be shared (privacy) (Sec. 1).
- Assumes two source-trained models (shared and personalized encoders/classifiers) are transferred; target data unlabelled and available as a batch (offline clustering), although the abstract calls it "online calibration".

## Method
- Stage 1 (source): shared encoder with DANN-style gradient reversal against a subject discriminator; personalized encoder trained multi-task (emotion + subject id); CLIP-style contrastive loss between shared and personalized bottleneck features of the same sample (Eq. 7-13).
- Stage 2 (target): GMM clustering of combined shared+personal features, initialised from classifier outputs (Eq. 14); pseudo-label weight JMDS = LPG x MPPL (from CoWA-JMDS, Eq. 15-18); weighted CE + mixup with confidence-weighted mixing (Eq. 19-22); mutual-information maximisation between two non-overlapping crops of the same sample (Eq. 23-24). Classifier frozen, feature extractor updated (Sec. 4).

## Datasets, splits, metrics
- SEED (3 classes, 15 subjects) and DEAP (valence, arousal binary at threshold 5; 4-class quadrants) (Sec. 5.1-5.2).
- Leave-one-subject-out: 14 (SEED) or 31 (DEAP) source subjects, 1 target (Sec. 5.2).
- 1-s samples; DE in 5 bands; moving-average filter with a 10-s window (Sec. 5.2). Accuracy (mean +/- std).
- MLP encoders (310-128-64 SEED; 128-96-64 DEAP). Code: https://github.com/heibaipei/DCIM.

## Key results
- Abstract: 89.2% on SEED, 61.6% on DEAP.
- Table 3 (pre-training ablation, accuracy): Multi-task+ctr 0.873 +/- 0.02 (SEED), 0.586 (DEAP valence), 0.613 (arousal), 0.412 (4-class); DANN alone 0.797 SEED.
- Table 4 (pseudo-label methods; values as parsed from a jumbled text layout): Proposed 0.883 SEED, 0.537 valence, 0.62 arousal, 0.384 4-class; SHOT++ 0.872 / 0.546 / 0.616 / 0.383; CoWA 0.88 / 0.566 / 0.571 / 0.374.
- Table 1 (SEED vs FAFD, DANN, DGCNN, IAG, JDA) and Table 2 (DEAP valence): row-value alignment is lost in the extracted text, so I do not quote per-method numbers; best "Both-result" on SEED appears as 0.883 +/- 0.01.
- Sec. 6.4: combining shared and personal features without decoupling 0.518 vs 0.603 after decoupling (DEAP; dimension not stated).

## Limitations stated by the authors
- GMM/clustering is sensitive to initial points; when both source classifiers are poor on a subject, adaptation helps little (Sec. 6.1).
- Future: graph encoders, more features, use a few true labels (Sec. 7).

## Limitations I see
- Abstract figures (89.2% SEED, 61.6% DEAP) do not match the best values I can read in the tables (0.883 SEED; 0.603 DEAP individual-result in Table 2). Unresolved.
- 10-s moving-average smoothing of DE features over adjacent 1-s samples uses temporal context of the target trial; typical for SEED but it inflates sample-level accuracy and is not an online setting.
- Gains over SHOT++ and CoWA are small (about 0.3-1 point on SEED) and mixed on DEAP (CoWA higher on valence).
- No hyperparameter selection protocol stated (alpha, beta, gamma fixed); unclear whether they were tuned on target subjects.
- SEED has three sessions per subject; which sessions were used is not stated.

## Code and data
- Code link given (above). Public datasets.

## Relations and conflicts
- EEG-only SFDA; comparison baselines are SHOT++ and CoWA (general SFDA), not EEG-specific SFDA.
- Confirms that this EEG-emotion SFDA paper does not use eye movement.
