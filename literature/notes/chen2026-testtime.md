# chen2026-testtime: Test-Time Logit Prompting for Source-Free Missing Modality Adaptation (TLP)

- Authors: Taixi Chen, Nancy Guo (SUNY Binghamton). arXiv 2609.02039v2 (11 Dec 2026); venue not stated.
- Level A. Read: full text including supplementary tables.
- Setting: source-free TTA of a frozen vision-language model (CLIP-based) under missing image or text. Modalities: image + text. Missing modality: yes (missing in train and test, or only at test).

## Problem and assumptions
- Missing-modality methods (generation, joint representations, missing-aware prompts) need the source data; TTA methods (TENT, TPT, TDA, ...) ignore modality availability (Sec. 1).
- The modality-availability condition of each test sample is known (which input is missing).
- The test stream contains some modality-complete samples for the consistency term (otherwise it is dropped).

## Method (Sec. 3)
- Backbone frozen. A pool of class-wise logit offsets, one per availability condition {complete, missing m1, missing m2}, added to the output logits (Eq. 6-8).
- Uniform prediction alignment (UPA): MSE between the batch-mean prediction for each condition and a uniform class distribution (Eq. 11), a class-balance prior.
- Modality-complete consistency (MCCR): KL from each incomplete sample's prediction to that of its nearest modality-complete test sample in feature space (Eq. 12-16).
- Only a few hundred parameters are updated online.

## Datasets, splits, metrics
- MM-IMDb (F1-macro), UPMC Food-101 (accuracy), Hateful Memes (AUROC). Missing rate 70% main; 50/70/90% for test-only missing. Batch size 32.
- Baselines: temperature scaling, TENT, EcoTTA, CASP, TPT, TDA, TPS, BCA, SCA, DMN-ZS, DPE, DLAE.

## Key results
- Table 1 (70% missing, train and test): average over nine settings TLP 64.47 vs non-adapted 61.05; TENT 53.74 (TENT collapses on MM-IMDb, e.g. 13.87 vs 44.76). TLP MM-IMDb 52.55 / 56.12 / 52.72 vs baseline 44.76 / 48.78 / 46.41.
- Fig. 3: test-only missing on Hateful Memes; text says near-zero degradation (0.6905 vs complete 0.6868) with 70% missing images.
- Table 2: UPA alone gives most of the gain on MM-IMDb and Food-101; MCCR helps AUROC on Hateful Memes; a single global logit offset is worse than condition-specific offsets.
- Table 3: order sensitivity std at most 0.08 over 10 permutations; prompts transfer to unseen batches.
- Fig. 4: added to MMP, DCP and SyP at test time, TLP improves F1 across 10-90% missing rates on MM-IMDb.

## Limitations stated by the authors
- None stated.

## Limitations I see
- UPA pushes each condition's mean prediction toward uniform, which assumes balanced classes in the test stream; this would hurt for a single subject's session where class proportions follow the stimulus design (in SEED family they are near-balanced per session, but not per batch).
- Hyperparameters (learning rate, loss weights) and how they were chosen are not reported in the main text.
- Only vision-language data; no physiological signals; no cross-subject shift on top of missing modalities.
- Code "will be released after acceptance".

## Code and data
- No code yet. Public benchmarks.

## Relations and conflicts
- Like ramazanova2025-test (MiDl) and guo2025-smoothing (SuMi), it treats missing modality as a test-time shift, but with a frozen backbone and logit-only adaptation. Its finding that TENT degrades under missing modality agrees with yang2024-testtime (READ) and ramazanova2025-test.
- Its use of modality-complete samples as anchors for incomplete ones parallels wu2026-aligning (complete-to-incomplete guidance, but UDA with source).
