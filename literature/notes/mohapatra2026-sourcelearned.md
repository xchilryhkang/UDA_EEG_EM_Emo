# mohapatra2026-sourcelearned: Source-Learned Reliance for Selective Test-Time Adaptation of Multimodal Time Series (CARAT)

- Authors: Payal Mohapatra, Yueyuan Sui, Haodong Yang, Benjamin Lundell, Stephen Xia, Qi Zhu (Arm, Northwestern). arXiv 2610.07499v1 (5 Oct 2026), preprint.
- Level A. Read: full main text; appendix read only for splits.
- Setting: source-free episodic TTA (batch adapted, predicted, then reset) for multimodal wearable time series under synthetic per-stream corruption and missingness. Modalities: IMU and physiological streams (BVP, EDA, ECG, etc.). Missing / unreliable modality: yes (five corruption types, including discrete missingness, applied to modality subsets).

## Problem and assumptions
- Multimodal TTA methods (READ, SuMi, PTA, AEO, TSA) judge reliability by cross-modal agreement, which fails for heterogeneous sensors that disagree by design, or by trying modality subsets, which costs extra passes (Sec. 1).
- The backbone supports missing inputs (a trained missingness token) and separable per-modality representations before fusion.
- Clean source statistics are available to train per-modality one-class detectors offline (reconstruction error + PSD distance).

## Method (Sec. 3)
- Source training: asymmetric modality-dropout curriculum whose per-modality dropout rates follow windowed gradient norms at modality input projections; the converged norms give a frozen reliance profile per modality.
- Test time: a one-class detector flags suspect streams per sample. If the unflagged streams hold enough reliance mass (threshold), the suspect set is replaced by the missingness symbol (omission); otherwise suspect encoder outputs are scaled by learnable gains in (0, 1) (attenuation). Only normalisation and attenuation parameters are updated with a sample-weighted entropy loss.

## Datasets, splits, metrics
- DSADS, PAMAP2, DaliaHAR, WESAD (3-class stress, ten chest/wrist streams). Subject-level splits (PAMAP2: subject-wise 3-fold CV; others per Appendix B). 50 / 50 / 45 / 95 corruption conditions per backbone. Backbones MAESTRO, ShaSpec, Flex-MoE. Macro-F1, batch 64.
- Baselines: Static, TENT, EATA, SoTTA, READ, SuMi, PTA, AEO, TSA (eight TTA methods), all run on the same curriculum-trained backbones.

## Key results
- Table 1: overall macro-F1 (12 dataset-backbone settings equally weighted) Static 0.64, TENT 0.65, EATA 0.65; CARAT +1.58 F1 points over EATA (text) and best mean rank 2.42 (EATA 3.50, TENT 3.92, Static 5.42). Largest gains on ShaSpec (+4.39 over EATA on average).
- Text: on heterogeneous DaliaHAR and WESAD, TENT and EATA beat the multimodal PTA in all six settings (Flex-MoE about 0.68 / 0.54 vs PTA 0.60 / 0.50).
- Table 2 ablation (DaliaHAR-ShaSpec): no detector 0.60 vs full 0.67 on diverse corruption; oracle flags 0.68; uniform (non-asymmetric) training 0.60; no attenuation 0.66.
- Text: asymmetric training raises F1 at 20% / 40% missingness by 9.58 / 14.50 points over each backbone's original training.
- Efficiency: 9.49% fewer GFLOPs and 47.82% fewer updated parameters than EATA.

## Limitations stated by the authors
- Synthetic corruptions only; requires backbones with trained omission and separable pre-fusion representations; the frozen prior may become stale; attenuation cannot help when all streams are uninformative; future work on prior refresh, abstention and natural failures (Sec. 5).

## Limitations I see
- Gains over EATA are small (about 1.6 F1 points) and the paper itself notes the comparison across datasets is observational.
- Detectors need clean source statistics; the method is source-free for adaptation but not for detector training.
- No EEG or eye tracking; WESAD stress is the closest affective task.

## Code and data
- No code link in the text I read. Public datasets.

## Relations and conflicts
- Directly challenges cross-modal agreement as a reliability signal, which is what READ (yang2024-testtime), SuMi (guo2025-smoothing) and UF-AMA's agreement-based screening (wang2026-ufama) rely on; EEG and EM also measure different processes.
- Its finding that unimodal TTA (TENT, EATA) matches or beats multimodal TTA on heterogeneous sensors is evidence relevant to EEG + EM.
- Modality-dropout curriculum links to the augmentation sub-area (modality dropout).
