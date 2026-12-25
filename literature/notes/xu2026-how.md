# xu2026-how: How Much of Cross-Subject EEG Emotion Recognition Is Stimulus Memorization?

- Authors: Haiyan Xu, Konstantinos N. Plataniotis (University of Toronto). arXiv 2610.28422v1 (Oct 2026).
- Level B. Read: full text.
- Setting: evaluation study. EEG only; SEED (3-class, 15-fold LOSO) and FACED.

## Problem and assumptions
- On stimulus-defined datasets (SEED, FACED) the emotion label is a deterministic function of the video, so an encoder that recognises the video gets the label free; standard LOSO reuses the same videos for training and test subjects (Sec. 1).

## Method
- Three diagnostics on released contrastive cross-subject encoders (e.g. CLISA-family, MSHCL, DAEST): linear stimulus-identity probe; transferability of the video signal across subjects; accuracy drop under joint subject-and-stimulus hold-out (LOPMO), corrected by a permuted-label control.

## Key results
- Table 1: stimulus identity is linearly decodable at 6-15 times chance (SEED-3 chance 6.67%).
- Table 1: corrected accuracy drop when test videos are unseen ranges from 2.17 to 44.43 points across encoders and datasets.
- Table 2 (FACED-2 example): DAEST loses 20.75 points (corrected 26.12); MSHCL 2.40 (corrected 5.35).

## Limitations stated by the authors
- The joint hold-out uses a reduced video set and frozen encoders, so the drop is a lower bound (Sec. 2.4).

## Limitations I see
- EEG only; no eye-movement models; EM features are also stimulus-driven (gaze follows the video), so the effect may be larger for EEG + EM.

## Code and data
- Not checked.

## Relations and conflicts
- Challenges all SEED-family LOSO results in this review (including EEG + EM UDA papers), since every subject sees the same clips. shi2026-contextaware reports a stimulus-disjoint protocol, where EM-based models lose 10-14 points, which is consistent with this paper.
