# jimenezguarneros2024-cfdacsf: CFDA-CSF: A Multi-Modal Domain Adaptation Method for Cross-Subject Emotion Recognition

- Authors: Magdiel Jiménez-Guarneros, Gibran Fuentes-Pineda. IEEE TAFFC 15(3), 2024.
- Level B. Read: full text.
- Setting: cross-subject UDA, LOSO per session. Modalities: EEG + EM. Missing modality: no.

## Problem and assumptions
- Multimodal UDA methods align only the global feature space; fine-grained per-modality structure and target discriminability are ignored (Abstract).

## Method
- Coarse alignment over the global (fused) features and fine-grained alignment between modalities within each domain (CMD with second moment); intra-domain correlated features; a separability term on the target subject (weight v = 0.1).

## Datasets, splits, metrics
- SEED, SEED-IV, SEED-V; LOSO within each session; 5 runs with different initialisations. Hyperparameters set by coordinate descent (data used for the search not stated); 35 epochs fixed.

## Key results
- Abstract: per-session averages 93.05 / 85.87 / 91.20 (SEED), 85.72 / 89.60 / 86.88 (SEED-IV), 88.49 / 91.37 / 91.57 (SEED-V).
- Table VII: best single runs reported alongside averages (e.g. SEED session 1 best 94.01).
- Comparison with prior SOTA uses reported numbers from other papers (Table VI), e.g. MSBLS 90.16 on SEED.

## Limitations stated by the authors
- Not found in the parts read.

## Limitations I see
- Hyperparameter search procedure and its data are not specified; best-run numbers are reported next to means.
- Requires source data at adaptation.

## Code and data
- No code link found.

## Relations and conflicts
- Second-best baseline in jimenezguarneros2024-mmda and a standard baseline in wang2026-ufama (87.40 on SEED-IV quoted there, a different number from this paper's per-session values, because UF-AMA mixes sessions).
