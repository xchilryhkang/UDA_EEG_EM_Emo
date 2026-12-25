# jia2025-multimodal2: A Multimodal BiMamba Network with Test-Time Adaptation for Emotion Recognition Based on Physiological Signals (BiM-TTA)

- Authors: Ziyu Jia, Tingyu Du, Zhengyu Tian, Hongkai Li, Yong Zhang, Chenyu Liu (CASIA, BJTU, NTU et al.). Venue: NeurIPS 2025.
- Level A. Read: full text including appendix A.4-A.11.
- Setting: TTA on a test split with randomly masked multimodal data, **trial-wise 10-fold CV (no cross-subject shift)**. Modalities: DEAP EEG + EOG + EMG; MAHNOB-HCI EEG + ECG + GSR. No eye tracking. Missing modality: partial (random masking, ratios 0.2 to 0.8).

## Problem and assumptions
- Long-range intra-modal and inter-modal dependencies in physiological signals, plus sensor dropout / poor contact causing missing data that enlarges distribution shift (Sec. 1).
- The "source" and "target" are the train and test folds of the same pooled subjects; the shift is within-subject variation plus masking.

## Method
- Backbone: per-modality BiMamba (forward and reversed SSM, gating) and an inter-modal BiMamba run over the concatenated channel axis; auxiliary unimodal classifiers (Eq. 1-10).
- TTA: two-level entropy filtering (low multimodal entropy, high weighted unimodal entropy) with thresholds relaxed linearly over iterations; mutual information sharing loss; EATA-style weighting exp(Ent0 - Ent) (Eq. 11-19). Only the first conv of the initial encoder, the first FC of the inter-modal block, and BN layers are updated.
- The TTA part is close to SuMi (guo2025-smoothing, cited as [39]): the complementary-probability loss (Eq. 16-17) and the weighted loss (Eq. 18-19) have the same form as SuMi Eq. 5-8. The paper does not compare with SuMi.

## Datasets, splits, metrics
- DEAP (32 subjects, threshold 5) and MAHNOB-HCI (27 usable subjects, threshold 5); 4-s non-overlapping segments; trial-wise 10-fold CV with 20% of the training folds for validation; same trial never in both train and test (Sec. 4.2, A.4).
- Accuracy for valence and arousal. Baselines without missing data: SVM, EEGNet, ACRNN, HetEmotionNet, TSception, LGGNet, EEG-Deformer, MambaFormer, SST, VSGT. TTA baselines: Tent, EATA, READ, 2LTTA.

## Key results
- Table 1 (no missing data, accuracy): DEAP valence 0.673, arousal 0.641; MAHNOB-HCI valence 0.650, arousal 0.635. Next best on DEAP valence VSGT 0.631.
- Table 2 (DEAP, improvement over No Adapt in percentage points, averaged over mask ratios): BiM-TTA +1.172 valence, +1.309 arousal; 2LTTA +0.858 / +0.429; READ +0.781 / +0.372; Tent -0.162 / +0.101.
- Table 3 (MAHNOB-HCI): BiM-TTA +1.089 valence, +0.506 arousal.
- Absolute accuracies with missing data are not reported in the main text; appendix Table 5 gives about 0.61 valence and 0.63 arousal on DEAP with masking (averaged over ratios).

## Limitations stated by the authors
- Latency and resources on wearable real-time systems not evaluated; multi-task applicability (sleep, motor imagery) not validated (A.11).

## Limitations I see
- No cross-subject evaluation; the TTA gains (about 1 point) are small and given without variance or significance tests.
- "Missing data" is random masking of signal values at given ratios; whether whole modalities are dropped is not specified in the main text.
- Hyperparameters (iterations = 7, smoothing, weights) are chosen from curves on the same DEAP test results (A.9); unclear whether the 20% validation split was used for this.
- EOG here is an electrode signal, not eye-tracker EM; results do not transfer directly to SEED-style EM features.

## Code and data
- Checklist states code and weights are released via an anonymous link; no URL in the text. Public datasets.

## Relations and conflicts
- Previously "BiM-TTA" in the human's search list (CLAUDE.md scope 4); located and read.
- Overlaps strongly with SuMi; reports small gains over READ and 2LTTA (Lei and Pernkopf).
