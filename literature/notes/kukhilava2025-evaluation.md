# kukhilava2025-evaluation: Evaluation in EEG Emotion Recognition: State-of-the-Art Review and Unified Framework (EEGAIN)

- Authors: Natia Kukhilava, Tatia Tsmindashvili, Rapael Kalandadze, Anchit Gupta, Sofio Katamadze, François Brémond, Laura M. Ferrari, Philipp Müller, Benedikt Emanuel Wirth. arXiv 2505.18175v1 (May 2025).
- Level B. Read: full text skimmed for protocol findings; result tables garbled.
- Setting: review of 216 EEG emotion papers (2018-2023) plus an evaluation framework. EEG only.

## Problem and assumptions
- No unified evaluation protocol: inconsistent ground-truth definition, metrics, splits and datasets (Abstract).

## Method
- Literature analysis of evaluation choices; EEGAIN framework (preprocessing, LOSO / LOTO / fixed subject-independent splits, metrics) for AMIGOS, DEAP, DREAMER, MAHNOB-HCI, SEED, SEED-IV; validated with EEGNet, DeepConvNet and two other public models.

## Key results
- 42.4% of reviewed papers use one dataset and 46.5% two; only 0.5% use six (Sec. III).
- LOSO is the dominant subject-independent protocol on SEED and SEED-IV; split variants (e.g. one-to-one subject transfer) are inconsistent across papers.
- Many papers report only accuracy; F1 is used in a minority of experiments; label thresholds for DEAP-style datasets differ, changing class balance.

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- Covers papers up to 2023; no multimodal or DA-specific guidance.

## Code and data
- Code: https://github.com/EmotionLab/EEGain.

## Relations and conflicts
- Agrees with liu2025-libeer and liu2026-libemer that cross-paper comparisons on SEED-family datasets are unreliable without a common protocol.
