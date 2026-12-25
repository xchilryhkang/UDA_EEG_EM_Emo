# jimenezguarneros2024-mmda: MMDA: A Multimodal and Multisource Domain Adaptation Method for Cross-Subject Emotion Recognition From EEG and Eye Movement Signals

- Authors: Magdiel Jiménez-Guarneros, Gibran Fuentes-Pineda, Jonas Grande-Barreto. IEEE Transactions on Computational Social Systems 12(5), 2025 (id year 2024 from early access).
- Level B. Read: full text.
- Setting: multi-source UDA (each training subject a separate source), LOSO. Modalities: EEG + EM. Missing modality: no.

## Problem and assumptions
- Multimodal DA suffers negative transfer from poorly aligned or irrelevant source subjects (Abstract).

## Method
- Marginal and conditional alignment between each source subject and the target; prioritisation of relevant alignments (transferability weights; OTCE code used); improved EEG features; a max-based multimodal feature selector for fusion. EMA of weights.

## Datasets, splits, metrics
- SEED, SEED-GER, SEED-IV, SEED-V. LOSO in two settings: sessions mixed into one dataset, and per session. Hyperparameters from small grids (learning rate, weight decay, trade-offs, radius), one value changed at a time; the data used for the search are not stated. Accuracy, F1.

## Key results
- Text (mixed sessions): beats the second-best method, CFDA-CSF, by 4.35 (SEED), 1.53 (SEED-GER), 4.91 (SEED-IV), 1.88 (SEED-V) accuracy points. Table II values are garbled in the extraction.
- Text: exceeds the state of the art in 8 of 11 per-session evaluations.
- Table VI: replacing the selector with a weighted sum costs 2.13 / 2.90 / 0.17 points.

## Limitations stated by the authors
- Not found in the parts read; they note other methods' code is not shared, which hampers reproduction.

## Limitations I see
- Hyperparameter selection data unspecified; needs all source subjects at adaptation; per-source alignment cost grows with the number of subjects.

## Code and data
- No code link for MMDA found.

## Relations and conflicts
- Baseline in wang2026-ufama (85.54 on SEED-IV quoted) and wu2026-aligning.
