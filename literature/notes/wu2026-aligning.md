# wu2026-aligning: Aligning the Incomplete: Joint Distribution Calibration for Multimodal EEG-Eye Emotion Recognition (GUARD)

- Authors: Yang Wu, Jinpeng Li (SCUT). arXiv 2609.39413v1 (30 Sep 2026); AAAI-27 copyright notice in the PDF footer (acceptance status not verified).
- Level A. Read: full text (main paper; supplementary not available).
- Setting: cross-subject UDA (source and unlabelled target trained together) with the target's eye movements (EM) missing. Modalities: EEG (DE, 62 x 5) + EM features (33 for SEED and SEED-V, 31 for SEED-IV). Missing modality: yes (EM missing in target, 100% or partial in Fig. 3).

## Problem and assumptions
- Cross-subject shift and missing EM occur together; doing domain adaptation and imputation separately compounds errors (Introduction, "asymmetric joint distribution collapse").
- Source subjects have complete EEG + EM; target subjects have EEG only.
- **Not source-free**: the three stages "are executed sequentially within every epoch and iterated over the entire training process" (Experiments A), and Stage 1 uses a GRL domain discriminator across subjects, so labelled source data and unlabelled target EEG are used together.

## Method
- Stage 1: multi-view embeddings per modality, attention fusion, per-modality Transformers, fusion Transformer, MLP classifier; cross-modal Transformer-decoder reconstructor trained with gradient-weighted MSE (G-MSE: per-sample, per-channel weights from |dL/dx|, EMA 0.9); DANN-style adversarial loss (Eq. 2-8).
- Stage 2: MLP generator G maps EEG to EM; trained with weighted reconstruction plus perceptual losses through the frozen main model (Eq. 9-10).
- Stage 3 (target EEG only): mapping net M gives latent EM from EEG latent; cycle loss on EEG reconstruction, latent consistency, and distillation back to G (Eq. 11-17).
- Inference: complete samples go straight to the multimodal model; samples missing EM use G(EEG).

## Datasets, splits, metrics
- SEED (paper states 12 subjects with EEG + EM), SEED-IV (15), SEED-V (16). LOSO; mean and std accuracy across subjects (Table 1). Ablation on session 2 only (Table 2).
- Baselines: multimodal UDA (DCCA, JDA, MWACN, CFDA-CSF, MMDA, CMSLNet, MHESA, CSMM, CMGNN, MACDB) and EEG-only methods for the missing-EM setting (TCA, DGCNN, DANN, RGNN, BiDANN, BiHDM, PGCN, UDDA, BGAGCN-MT). **Baseline numbers are copied from the original papers** (Table 1 caption).

## Key results
- Table 1, complete modalities (mean accuracy %): GUARD 94.99 (SEED), 92.26 (SEED-IV), 95.30 (SEED-V); text says CSMM 94.96 on SEED, CMGNN 90.21 on SEED-IV, and GUARD 4 points above MMDA on SEED-V.
- Table 1, EEG-only target: GUARD 91.06 (SEED), 77.33 (SEED-IV); text says second best is BGAGCN-MT 89.66 and 75.78. No SEED-V result in the main table.
- Table 2 (session 2): GUARD 92.47 (SEED) and 96.12 (SEED-V) complete; with EM missing 89.84 (SEED) and 77.7 (SEED-V). Ablations with EM missing: without EM encoder 84.57 / 70.82; generator fidelity loss only 85.81 / 73.29; without G-MSE 85.63 / 75.91; without Lself 84.94 / 73.82.
- Fig. 3: on one hard subject (SEED-V session 2, subject 6), GUARD beats GenDA and DAGen pipelines at every EM mask ratio.

## Limitations stated by the authors
- None stated explicitly in the main text.

## Limitations I see
- Not source-free and transductive: the target subject's EEG is used during training together with source data; it does not cover deployment without source data.
- Missing-EM comparison is against EEG-only methods with numbers copied from papers that use different protocols, not against missing-modality multimodal methods; the decoupled GenDA / DAGen baselines are shown only on one subject (Fig. 3).
- The 77.7 SEED-V missing-EM result (Table 2) is far below its complete-modality 96.12, so the EM-to-EEG gap is large on SEED-V; this is not discussed.
- Model selection and stopping rule are not described (300 epochs, fixed weights); unclear whether target labels influenced any choice.
- EM is either fully present or fully missing per sample; unreliable or noisy EM (present but corrupted) is not tested.
- Main-table column parse in the PDF text is ambiguous; I took only numbers that the text also states.

## Code and data
- The abstract says code and models are public; no URL in the text I have. Public SEED datasets.

## Relations and conflicts
- Closest paper to the project topic among the core set: cross-subject + EEG + EM + missing EM in target, but with source data available (UDA), not SFDA/TTA.
- Same group as liu2025-multitosingle and IDEAL; cites MMDA, CFDA-CSF, MACDB (jimenezguarneros), CSMM (zhu2025-multimodal), CMGNN, Mi-CGA (nguyen2025-micga).
- Reported SEED complete-modality 94.99 vs CSMM 94.96: within noise; the "state of the art" claim on SEED rests on 0.03 points.
