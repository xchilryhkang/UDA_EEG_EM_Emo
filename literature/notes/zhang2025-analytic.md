# zhang2025-analytic: Analytic Continual Test-Time Adaptation for Multi-Modality Corruption (MDAA)

- Authors: Yufei Zhang, Yicheng Xu, Hongxin Wei, Zhiping Lin, Xiaofeng Zou, Cen Chen, Huiping Zhuang (SCUT et al.). Venue: ACM MM 2025 (DOI 10.1145/3746027.3755545; arXiv 2410.22373v2).
- Level A. Read: full text (main paper; appendix not read).
- Setting: multimodal continual TTA (MM-CTTA), source-free, no backpropagation. Modalities: audio + video (CAV-MAE). Missing modality: no; corruption alternates between modalities.

## Problem and assumptions
- Continual shifts cause catastrophic forgetting, and corruption that switches between modalities magnifies reliability bias (Sec. 1, Fig. 1).
- Frozen encoders; per-feature-type linear "analytic classifiers" (ACs) whose source statistics are stored as two matrices P = X^T X + gamma I and Q = X^T Y (Eq. 4). This is a compact summary of source features, not raw source data.

## Method
- ACs solved in closed form by class-balanced ridge regression (Eq. 1-5); at test time, recursive update P += X^T X, Q += X^T Y_soft gives the joint optimum over source and all seen target data (Theorem 1, Eq. 8-9), so nothing is forgotten by construction.
- Dynamic Late Fusion Mechanism: the AC with highest max posterior is the leader; another AC is updated with the leader's top-k soft pseudo-label only when the leader's confidence exceeds it by a threshold (Eq. 10, Fig. 3).
- Expanded feature dimension 8000; cost dominated by an 8000 x 8000 matrix inversion.

## Datasets, splits, metrics
- Kinetics50-C and VGGSound-C (READ corruptions, severity 5). Two tasks: progressive single-modality corruption (online, batch 1) and interleaved modality corruption (batch 64). Top-1 accuracy.
- Baselines: Tent (LN), SAR, EATA, MM-TTA, READ, READ+SRM (CoTTA restoration).

## Key results (from the text; the PDF tables extract with shifted columns)
- Progressive task: MDAA beats prior methods by 3.00-3.57 points (audio) and 3.03-6.22 points (video) on Kinetics50-C, and 0.94-1.10 (audio) and 0.13-0.18 (video) on VGGSound-C, on average (Sec. 4.2). Most baselines collapse below the source model in the online batch-1 setting.
- Interleaved task: MDAA beats READ by 2.39-6.84 and EATA by 0.60-7.28 points on average (Sec. 4.2).
- Ablation (Table 6): ACs alone collapse on VGG-audio (about 0.5%); adding DLFM gives +33.7 to +33.9 points there.
- Efficiency (Table 7): about 9 GB VRAM vs 37-72 GB for gradient-based methods.

## Limitations stated by the authors
- Weaker when corruption barely affects the source model, because only the linear heads adapt (Sec. 4.2). Future: more modalities.

## Limitations I see
- Stores source sufficient statistics (P, Q); under a strict source-free definition this is a form of retained source information.
- Only linear heads adapt; deeper feature shift (e.g., subject-specific EEG) is not corrected.
- Thresholds and top-k (2 for Kinetics, 7 for VGGSound) chosen per dataset on test results.
- No missing-modality case; no physiological data.

## Code and data
- No code URL in the extracted text. Public datasets.

## Relations and conflicts
- Continual multimodal TTA line with READ (yang2024-testtime) and CoTTA (wang2022-continual). Reported READ collapse under audio corruption agrees with guo2025-smoothing's observations on strong OOD.
