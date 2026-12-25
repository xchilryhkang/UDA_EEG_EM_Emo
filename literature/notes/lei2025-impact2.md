# lei2025-impact2: Impact of Trial-wise and Test Data Leakage on EEG-Based Emotion Classification

- Authors: Peihong Lei, Mengyao Wu, Wenjun Yi, Hanlin Mo (Xidian University). 2025 (workshop / proceedings format).
- Level B. Read: full text (abstract-level numbers used).
- Setting: evaluation study on DEAP, EEG only, binary valence and arousal.

## Problem and assumptions
- Two common leakage patterns inflate results: test data leakage (hyperparameters tuned on the test set) and trial-wise leakage (segments of one trial in both train and test) (Abstract).

## Method
- Four processing conditions (normal, test leakage, trial-wise leakage, both) applied to six deep models with everything else fixed; class-average feature topographies visualised.

## Key results
- Abstract: under each leakage condition all six models beat the normal setting; minimum improvement 35.71% (valence) and 25.00% (arousal) accuracy (relative units as stated by the authors). Severity: combined > trial-wise > test leakage. CNN models are most affected, transformers least.

## Limitations stated by the authors
- Not extracted.

## Limitations I see
- DEAP only (dropped from this project's datasets); the effect size on SEED-family cross-subject settings is not measured.

## Code and data
- Not checked.

## Relations and conflicts
- Quantifies the test-set tuning flaw found in shao2025-pfctta, imtiaz2026-practical, li2026-joint and zhu2025-multimodal.
