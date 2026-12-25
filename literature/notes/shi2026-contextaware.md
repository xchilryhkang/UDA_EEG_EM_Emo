# shi2026-contextaware: Context-Aware Topological Distillation Graph Network for Asymmetric EEG-Eye Movement Emotion Recognition (CTD-GNet)

- Authors: Peijun Shi, Xiujin Zhu, Zhenguo Lao, Chee-Onn Chow, Wei Ru Wong, Zhen Liu, Xiaobing Jiang (U. Malaya, HUST Union Hospital). arXiv 2610.26084v1 (19 Oct 2026), submitted to IEEE TAFFC.
- Level A. Read: full text.
- Setting: supervised cross-subject LOSO, no adaptation to the target subject (except transductive session-wise standardisation). Modalities: EEG (DE 62 x 5, 4-s windows, no smoothing) + EM (33 / 31). Missing / unreliable modality: yes (EM missing at 20-100% of windows, and Gaussian EM noise).

## Problem and assumptions
- Symmetric fusion treats EEG and EM alike, classifies windows independently, and collapses when EM is lost (e.g., cross-attention fusion falls to 24.0% on SEED-IV without EM) (Sec. 1).
- EM and past windows are privileged information; an eye-tracker validity flag marks missing windows, whose EM is set to the training mean (Sec. 3.4).
- **Session-wise calibration**: every feature is standardised with the mean and std of its own recording session, test session included, without labels; the authors call it transductive and apply it to all methods (Sec. 4.1).

## Method (Sec. 3)
- Teacher: electrode graph with EEG node embeddings; adjacency from attention whose queries get electrode-specific context prompts (GRU over K = 5 past windows) and keys get electrode-specific EM prompts, plus a log physical prior (distance kernel + 27 symmetric pairs); EM gate on nodes; gated multimodal readout (Eq. 1-11). Proposition 1: a shared additive prompt is cancelled by the row softmax, motivating electrode-specific prompts.
- Student: single-window EEG-only graph with self-prompts (Eq. 12-14).
- Bidirectional distillation at graph (KL + Frobenius on adjacency), node-relation and logit levels, with gradients into both networks (Eq. 15-19).

## Datasets, splits, metrics
- SEED (12 subjects with EM) and SEED-IV (15). LOSO; in each fold **two training subjects are the validation set for early stopping and all selection; test labels never used** (Sec. 4.1). Three seeds; Wilcoxon with Holm correction. Stimulus-disjoint protocol also reported (Table 5).
- 17 baselines re-implemented under the same protocol: SVM, EEGNet, DGCNN, RGNN, MLP, RF, concatenation, BDAE, DCCA, DCCA-AM, TFN, LMF, MISA, cross-attention, Bimodal-LSTM, ModDrop, MMIN.

## Key results
- Table 1 (complete EM, accuracy %): teacher 84.91 (SEED), 76.17 (SEED-IV); worst subject 74.02 / 54.81. Student (EEG only) 64.10 / 42.04. The PDF text of the baseline rows is misaligned, so I take baseline values from Table 7 or the text only.
- Table 7 (EM missing rate 20 / 40 / 60 / 80 / 100%): SEED teacher 84.2 / 82.4 / 79.3 / 74.1 / 66.1; Bimodal-LSTM 83.6 / 82.8 / 80.3 / 74.2 / 61.0; MMIN 78.7 / 74.6 / 70.7 / 66.7 / 62.8. SEED-IV teacher 74.5 / 70.9 / 65.1 / 56.2 / 43.8; Bimodal-LSTM 74.3 / 70.4 / 63.2 / 52.1 / 37.2; MMIN 68.7 / 62.2 / 55.7 / 49.1 / 42.6.
- Table 7 (EM noise n = 1 std): teacher 80.5 (SEED), 66.5 (SEED-IV); Bimodal-LSTM 80.8 / 67.8 (the text's "9.3 and 11.9 points above" refers to single-window models only).
- Text: on clips unseen in training, the teacher leads on SEED with 77.1%.

## Limitations stated by the authors
- Two datasets from one lab; officially smoothed EM features; transductive session calibration (an online system would need a calibration recording or running statistics); models using EM lose 10-14 points on unseen clips vs 1.6-3.2 for EEG alone, so part of the EM accuracy is clip-specific; margins over Bimodal-LSTM and MMIN are not significant; the student gains little from distillation; possible EOG leakage in frontal EEG (Sec. 5.4).

## Limitations I see
- On SEED, Bimodal-LSTM is better than the teacher at 40-80% EM missing (Table 7); the "most accurate at every missing rate" claim holds only for SEED-IV.
- No adaptation to the target subject: missing / noisy EM is handled by training-time design, not by test-time correction.
- Missing EM is simulated as random windows; bursty real dropouts (blinks, calibration drift) are not simulated.

## Code and data
- Code promised at https://github.com/Peijun1122/CTD-GNet. Public SEED data.

## Relations and conflicts
- Gives evidence on evaluation protocol: under strict validation-subject selection, EEG-only DGCNN gets about 64% on SEED, and the paper cites LibEMER's 56.89% for the best EEG-eye model on SEED, far below the >85% often reported elsewhere (Sec. 4.1). This conflicts with the high LOSO numbers in wu2026-aligning, zhu2025-multimodal (CSMM) and others that use different smoothing, selection or target-data protocols.
- Robust EEG+EM without adaptation; complements wu2026-aligning (UDA with missing EM).
