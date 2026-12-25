# aslam2026-ttsdfar: TTSD-FAR: Test-Time Self-Distillation with Fisher-Anchored Restoration for Missing-Modality Emotion Recognition in LVLMs

- Authors: Muhammad Haseeb Aslam, Alessandro Koerich, Marco Pedersoli, Ali Etemad, Eric Granger (LIVIA ETS Montreal; Queen's). arXiv 2608.18386v1 (18 Aug 2026); AAAI copyright line (2027) in the PDF.
- Level A. Read: full main text (supplementary not available in the extracted text).
- Setting: source-free online TTA of a large video-language model (Video-LLaVA-7B) for emotion recognition with missing modalities at test time. Modalities: video (vision) + text (transcripts). Missing modality: yes (0-50% of samples, random masking at inference).

## Problem and assumptions
- Missing modality shifts LVLM internal representations (MMD 0.835 between complete and missing views of the same MELD samples; Fig. 1). Entropy-based TTA (TENT, EATA) collapses for autoregressive LVLMs; RAG fails when the observed modality is weak (Sec. 1).
- Perpetual adaptation drifts once converged; test streams are non-stationary.
- The stream contains modality-complete samples; adaptation happens only on them.

## Method (Sec. 3)
- Two LoRA adapters on a frozen LVLM: a frozen teacher LoRA trained on complete modalities and a student LoRA.
- On each modality-complete test sample, the student receives a synthetically masked copy and is trained to match the teacher's intermediate features on the full input (feature-level MSE self-distillation, Eq. 10-11). Missing-modality samples are only predicted with the student.
- Fisher-Anchored Restoration: an online Fisher diagonal of the student; a consolidation index (relative L1 change of the diagonal) switches from active to anchored (no updates); a Fisher mismatch index on new samples switches back to active when drift is detected.

## Datasets, splits, metrics
- MELD (text and vision missing), DFEW (vision missing), BAH (text missing, binary). Missing ratios 10-50%. F1. Baselines: no adaptation / zero-shot, TENT, EATA, RAG, perplexity-based generation; same frozen backbone.

## Key results
- Table 1 (MELD, F1, missing text 10 / 50%): no adaptation 0.5926 / 0.4785; TTSD-FAR 0.6115 / 0.5124; TENT about 0.17, EATA about 0.25-0.29 (collapse); RAG 0.5640 / 0.4660. Missing vision 50%: no adaptation 0.5775, TTSD-FAR 0.5915.
- Table 2 (DFEW, missing vision 50%): no adaptation 0.4434, TTSD-FAR 0.4775, RAG 0.4468.
- Table 3 (BAH, missing text 50%): zero-shot 0.6023, TTSD-FAR 0.6250, perplexity generation 0.6030.
- Fig. 3: TTSD without FAR is below TTSD-FAR at every missing rate.
- Cost: 44M of 7B parameters updated (0.629%); complete samples need two forward passes plus backpropagation.

## Limitations stated by the authors
- Computational overhead on complete samples (Sec. 4.3). No separate limitations section in the main text.

## Limitations I see
- Requires modality-complete test samples to adapt; with 100% missing, no adaptation occurs.
- The "teacher" LoRA is trained on complete source data, so the method is source-free only at test time.
- Missingness simulated by random masking; no subject-level shift analysis.
- Hyperparameters (FAR thresholds, decay) are in the supplementary, which I did not see.

## Code and data
- Code in the supplementary material, to be released. Public datasets (BAH 2026).

## Relations and conflicts
- Adds evidence that entropy-minimisation TTA collapses under missing modality (also yang2024-testtime, ramazanova2025-test, chen2026-testtime).
- Same "adapt on complete samples, transfer to incomplete" principle as ramazanova2025-test (MiDl), chen2026-testtime (MCCR) and li2026-calibrating (joint Gaussian from complete samples).
- Emotion recognition, but audiovisual-text, not physiological.
