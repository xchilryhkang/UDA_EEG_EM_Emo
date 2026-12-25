# liu2026-libemer: LibEMER: A Novel Benchmark and Algorithms Library for EEG-Based Multimodal Emotion Recognition

- Authors: Zejun Liu, Yunshan Chen, Chengxi Xie, Yugui Xie, Huan Liu (Xi'an Jiaotong University). arXiv 2509.19330v2 (Oct 2025), short paper.
- Level B. Read: full text (Table 4 extraction is garbled; values below only where confirmed).
- Setting: benchmark for EEG-based multimodal emotion recognition. SEED (EEG + EM, 12 subjects), SEED-V (EEG + EM), DEAP (EEG + peripheral). Subject-dependent (SD) and subject-independent (SI) tasks.

## Problem and assumptions
- No open implementations, no standard benchmark, little critical analysis for EEG multimodal emotion recognition (Abstract).
- "Most studies directly split data into train and test sets and report peak performance on test set without setting up validation set for model selection" (Sec. 2.4).

## Method
- Reimplemented methods (DNN, CNN, RNN, Transformer, GNN families) including CFDA-CSF, BDDAE, CMCM, DCCA, DCCA-AM, CRNN, Bimodal-LSTM, MCAF, G2G, HetEmotionNet; replication accepted within 10% of reported numbers (Table 3).
- Split 3:1:1 train / validation / test with no overlap; SI splits by subject; checkpoint with best validation F1 reported on test (Sec. 2.4-2.5).

## Key results
- Table 3 (replication): e.g. CFDA-CSF on SEED-V SI reported 80.01 vs reproduced 74.74; Bimodal-LSTM SEED SD 93.97 vs 84.21; MCAF SEED SD 96.26 vs 88.32.
- Table 4 (benchmark): accuracies under the strict protocol are much lower than published values (e.g. SD on SEED: DCCA-AM 82.01, CFDA-CSF 81.03; many SEED-V and SI values are far lower). Because the extracted table is garbled, I do not record SI values here; shi2026-contextaware cites 56.89% as LibEMER's best EEG-eye model on SEED (to be verified against the PDF table).
- Observation 2: task and fusion design matter more than backbone choice.

## Limitations stated by the authors
- Not stated in this short paper.

## Limitations I see
- Short paper; few datasets; no DA-specific protocol (DA methods given no target data?) is described in detail.

## Code and data
- Library linked as "LibEMER" in the abstract (URL not in extracted text).

## Relations and conflicts
- Strongest available evidence that EEG + EM SEED numbers in UDA papers (zhu2025-multimodal, wang2026-ufama, wu2026-ideal, tang2026-hadua) are not comparable with strict-protocol results. Same group as liu2025-libeer.
