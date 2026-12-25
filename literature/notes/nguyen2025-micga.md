# nguyen2025-micga: Mi-CGA: Cross-modal Graph Attention Network for robust emotion recognition in the presence of incomplete modalities

- Venue: Neurocomputing 623 (2025) 129342. DOI 10.1016/j.neucom.2025.129342
- Level: was A (provisional, title only); **demoted to related on 2026-12-18 after full read**: audio/visual/text conversational emotion recognition, which the human's Q1 rule sends to related.
- Setting: none (supervised, no DA/TTA). Modalities: audio (wav2vec), visual (MA-Net face features), text (DeBERTa). Missing modality: yes (simulated).

## Problem and assumptions
- Multimodal emotion recognition in conversation (ERC) with random missing modalities, including several missing at once (Sec. 1).
- Missingness is simulated with a fixed overall rate, the same in train, validation and test; every utterance keeps at least one modality (Sec. 3.2.2).

## Method
- Incomplete Multimodal Representation: unimodal encoders + random mask (GCNet protocol) + speaker embedding (Sec. 3.2).
- CGA-Net: GCN encoder + linear decoder reconstructs missing features from neighbouring utterances, blended with a smoothing factor (Eq. 10-12); multi-head GATv2 over the fully connected dialogue graph; pairwise cross-modal attention (Sec. 3.3).
- Loss: classification + reconstruction (KL "sparsity" form better than MSE) (Sec. 3.5, Fig. 7).

## Datasets, splits, metrics
- IEMOCAP (4-way, 6-way), CMU-MOSI and CMU-MOSEI (binary); 8:2 train/test split (Sec. 4.1); weighted F1. Missing rates 0.0-0.7.

## Key results (Table 3, average w-F1 over missing rates)
- IEMOCAP 4-way: Mi-CGA 81.50 vs GCNet 75.20. IEMOCAP 6-way: 62.65 vs 56.18. CMU-MOSI: 80.05 vs IMDer 79.30. CMU-MOSEI: 83.92 vs GCNet 83.76.
- At missing rate 0.7, IEMOCAP 4-way: 79.35 vs GCNet 71.38.

## Limitations stated by the authors
- Cross-modal learning helps less as missing rates rise (more noise from absent modalities) (Sec. 5.3).

## Limitations I see
- Text calls the 62.65 figure "accuracy" (Sec. 5.1) while Table 3 reports w-F1.
- In Table 3 the AE and CRA rows for CMU-MOSI are identical to their IEMOCAP 6-way rows, which looks like a copy error.
- Same missing rate at train and test; no shift between training and deployment missingness; no validation split described for IEMOCAP/MOSI (train/test 8:2 only).
- No physiological signals, no EEG, no eye movement, no DA.

## Code and data
- Code: https://github.com/dangkh/Mi-CGA. Public datasets.

## Relations
- Builds on GCNet and MMIN (zhao2021-missing). Relevant only as a missing-modality reconstruction reference; not EEG/EM.
