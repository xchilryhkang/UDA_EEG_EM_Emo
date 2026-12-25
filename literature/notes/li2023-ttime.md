# li2023-ttime: T-TIME: Test-Time Information Maximization Ensemble for Plug-and-Play BCIs

- Authors: Siyang Li, Ziwei Wang, Hanbin Luo, Lieyun Ding, Dongrui Wu (HUST). IEEE TBME (arXiv 2412.07228v1).
- Level B. Read: full text (tables partly garbled; numbers below only where readable).
- Setting: online TTA for cross-subject EEG BCI; unlabelled target trials arrive one at a time and are classified immediately. Modalities: EEG only (motor imagery). Missing modality: no.

## Problem and assumptions
- Existing TL for BCI assumes offline access to all unlabelled target trials; plug-and-play use needs online, calibration-free adaptation (Abstract).

## Method
- Source data aligned (Euclidean alignment); several classifiers initialised from source.
- For each incoming trial: ensemble prediction, then each classifier updated by conditional entropy minimisation plus adaptive marginal distribution regularisation (information maximisation with a stream-estimated class marginal).

## Datasets, splits, metrics
- BNCI2014001, BNCI2014002, BNCI2015001; LOSO; about 20 TL baselines including MCC, SHOT-IM, BN-adapt, PL, SAR, ISFDA, DELTA.

## Key results
- Abstract: T-TIME outperforms about 20 classical and state-of-the-art TL approaches.
- Table V (readable rows): EEGNet source 78.85 / 80.01 / 81.26; BN-adapt 72.94 / 77.32 / 78.40 (BN adaptation hurts on small online batches).

## Limitations stated by the authors
- Future directions listed in Sec. VI (not extracted).

## Limitations I see
- Motor imagery, EEG only; class balance of trials in MI datasets is fixed and balanced, unlike emotion streams.

## Code and data
- Code: https://github.com/sylyoung/DeepTransferEEG.

## Relations and conflicts
- Dongrui Wu group (also kan2026-cmcrd). Early EEG TTA reference for the online setting; its observation that BN adaptation degrades with tiny batches matches general TTA findings (niu2023-stable).
