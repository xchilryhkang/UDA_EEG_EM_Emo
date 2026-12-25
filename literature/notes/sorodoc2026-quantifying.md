# sorodoc2026-quantifying: Quantifying Data Leakage in EEG Emotion Classification: A Four-Tier Evaluation Framework

- Authors: Matei-George Sorodoc, Roxana Rusu Both. ICSTCC 2026.
- Level B. Read: abstract only.
- Setting: evaluation study, EEG only, DEAP plus one custom OpenBCI subject.

## Abstract-stated content
- Four evaluation tiers; 4-class macro-F1 falls from 0.579 (random split) to 0.229 (trial-aware) to 0.178 (LOSO).
- Trial leakage is the dominant inflation mechanism; once removed, MLP and GAT are statistically indistinguishable.
- A personalised recording exceeds 94% macro-F1 under trial-aware evaluation, but controls show a session confound.

## Limitations I see
- DEAP (dropped from this project); small custom set.

## Relations
- Agrees with lei2025-impact2 on leakage-driven inflation.
