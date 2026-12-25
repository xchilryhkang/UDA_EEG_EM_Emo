# li2025-spdim: SPDIM: Source-Free Unsupervised Conditional and Label Shift Adaptation in EEG

- Authors: Shanglin Li, Motoaki Kawanabe, Reinmar J. Kobler (NAIST, ATR, RIKEN). ICLR 2025 (arXiv 2411.07249v5).
- Level B. Read: full text (method and protocol); numeric tables not extracted cleanly.
- Setting: source-free UDA for EEG across subjects and sessions, under label shift. Modalities: EEG only (motor imagery, sleep staging). Missing modality: no.

## Problem and assumptions
- Riemannian statistical alignment on the SPD manifold (re-centring per domain) is state of the art for SFUDA without label shift, but under label shift aligning marginal moments over-corrects and hurts (Sec. 1, 3).
- A generative model: domain-specific forward models plus class priors that vary across domains.

## Method
- Source decoder trained end to end with SPD-manifold features and per-domain re-centring.
- Target: learn a single SPD-manifold-constrained parameter per target domain (bias or geodesic step) by information maximisation (entropy minimisation plus diversity), correcting the label-shift-driven over-correction. Uses all target-domain data (offline).

## Datasets, splits, metrics
- Simulations; four motor-imagery datasets (BNCI2014001, BNCI2015001, Zhou2016, BNCI2014004) with artificially introduced label shifts; sleep-staging datasets with natural label shift. Inner train / validation split (80/20) on source domains. Balanced accuracy.

## Key results
- Text: SPDIM(bias) is consistently at the top (cross-subject) or among the best under induced label shifts; significantly better than without adaptation and SPDDSBN (Table A4). Sleep staging improvements reported (Sec. 4.3).

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- EEG only and not emotion; per-domain offline adaptation with all target data.
- Information maximisation's diversity term itself assumes near-uniform class marginals, which the method counteracts only through its restricted parameterisation.

## Code and data
- Code with paper (not checked).

## Relations and conflicts
- Shows that marginal alignment hurts under label shift; relevant because a single subject's session in SEED-family data has fixed class proportions per stimulus design, and online batches can be highly imbalanced. Relates to the uniform-prior assumptions in chen2026-testtime and tang2026-hadua.
