# chen2026-beyond: Beyond Subject Independence: Counterbalanced Evaluation Reveals Stimulus Dependence in EEG Emotion Recognition

- Authors: Hao Chen, Jingcong Li (South China Normal University). arXiv 2612.22562v1 (14 Dec 2026).
- Level B. Read: full text.
- Setting: evaluation study. EEG only; FACED, SEED-VII, SEED-IV, cross-subject.

## Problem and assumptions
- Cross-subject evaluation reuses training stimuli; naive seen-vs-unseen comparisons confound exposure with stimulus difficulty (Abstract).

## Method
- Counterbalanced stimulus exposure evaluation (CSEE): two matched models trained on stimulus sets differing by a within-class swap score the same held-out trials; the exposure advantage is the average exposed-minus-unexposed accuracy (Eq. 1). Supervised DE and raw-waveform encoders, plus an inter-subject contrastive (CLISA-style) encoder.

## Key results
- FACED: exposure advantage +10.45 to +14.64 points for supervised encoders; +26.62 points with inter-subject contrastive alignment, whose unexposed accuracy is near chance (11.64% vs 11.11%).
- SEED-VII: +8.21 points (MLP on DE). SEED-IV: outcomes vary with stimulus structure (the extracted text is truncated).
- Controls rule out DE compression and scaler leakage as the main cause.

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- EEG only; small number of stimuli per class in SEED datasets limits counterbalancing.

## Code and data
- Not checked.

## Relations and conflicts
- With xu2026-how: aligning subjects over shared stimuli can amplify stimulus dependence. This is relevant to cross-subject alignment and pseudo-labelling methods (UDA and SFDA) evaluated with LOSO on SEED-family data.
