# shao2025-pfctta: PFC-TTA: Parameter-Free Classifier for Test Time Adaptation in Emotion Recognition

- Authors: Hengyi Shao, Liang Dong, Lei Li, Lin Zhang (BUPT). Venue: IJCNN 2025. DOI 10.1109/IJCNN64981.2025.11227210
- Level A. Read: full text (6 pages + appendix).
- Setting: online TTA, one target sample at a time; multi-subject source pooled. Modality: EEG only (raw, EEGNet). Missing modality: no.

## Problem and assumptions
- Online cross-subject EEG emotion recognition; gradient-based TTA is slow and forgets (Sec. I).
- Keeps all source features and labels in a memory bank at test time ("we retain all source domain samples in the memory bank", Sec. IV-D). So the method is source-free with respect to raw data but not with respect to source features; it is closer to a non-parametric classifier with source memory.
- Euclidean alignment (EA) of target trials requires a covariance mean over the target subject's trials (Eq. 1-2 applied to target, Sec. III-C); in a strict online setting this must be estimated incrementally, which is not described.

## Method
- Ten EEGNet encoders with different seeds trained on EA-aligned pooled source data; each has a memory-bank classifier: cosine similarity to stored features, top-m neighbours, softmax-weighted label vote (Eq. 3-8) (Sec. III-B).
- Target: encoders frozen; each target sample predicted by top-m vote; added to the memory bank if confidence exceeds a threshold (Eq. 9).
- Outputs of the ten models fused with Spectral Meta-Learner weights (leading eigenvector per class, Eq. 10-12).

## Datasets, splits, metrics
- SEED-IV (15 subjects, 4 classes) and DEAP (15 randomly chosen subjects, 4 quadrant classes) (Sec. IV-A, Table I). LOSO; 10 runs; accuracy; per-subject tables.
- Baselines (all EEGNet backbone): offline CSP, DAN, JAN, DANN, CDAN, MDD, MCC, SHOT; online BN-adapt, Tent, PL, T3A, CoTTA, SAR, T-TIME, NOTE.

## Key results
- Average accuracy (Tables II-III): PFC-TTA 51.47 (SEED-IV) and 51.53 (DEAP); second best T-TIME, with margins stated as 3.87 and 3.62 points; EEGNet without adaptation 37.10 and 37.06.
- Inference time 1.32 ms (SEED-IV) and 1.49 ms (DEAP) vs T-TIME 1.62 / 1.57 ms (table numbered IV, text says Table V).
- Ablation (Table V): EEGNet w/o EA 35.18 / 33.90; with EA 37.10 / 37.06; single encoder 46.32 / 44.89; ten encoders + SML 51.47 / 52.77.
- Continual transfer SEED-IV to 5 DEAP subjects (Table VI): PFC-TTA 50.78 to 48.36 (drop 2.42); other TTA methods drop at least 7.32.

## Limitations stated by the authors
- Future work on more complex scenarios and real-world BCI data (Sec. V).

## Limitations I see
- **Test-set model selection**: "The model parameters that achieved the best performance on the target domain were saved" (Sec. IV-B). This makes all numbers optimistic and violates the protocol rule used in this project.
- Per-subject values in the SEED-IV and DEAP tables are nearly identical for most baselines (e.g., EEGNet 45.72 vs 45.75 for S0, 43.08 vs 42.72 for S1), which is unlikely for two different datasets with different subjects; this needs checking before any number is reused.
- DEAP ablation (52.77) does not match the main DEAP table (51.53). Table I lists 48 channels for DEAP.
- Only 15 of 32 DEAP subjects, chosen at random; segment length and preprocessing not described.
- Continual "domains" D1-D5 are DEAP subjects after training on SEED-IV, which mixes cross-dataset and label-space issues.

## Code and data
- The paper says code is released on GitHub but gives no URL. Public datasets.

## Relations and conflicts
- Compares with T-TIME (li2023-ttime), SAR (niu2023-stable), CoTTA (wang2022-continual), NOTE. EEG only; no EM; no missing modality.
