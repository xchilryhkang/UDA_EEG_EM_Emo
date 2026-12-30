# Progress log

Where the project stands, so a new session can pick up without the old chat.
Append a new dated entry at the end of each work session; never edit old entries.
Decisions and their reasons stay in `logs/decisions.md`; this file says what is done, what is open and what comes next.

---

## 2026-12-26 (written 2026-12-26 from `logs/decisions.md`, git and the project files)

**Done**
- Literature review: `literature/papers.jsonl`, `report.md`, `gaps.json` (2026-12-18). Idea candidates in `ideas/candidates.md`; no `ideas/plan_final.md` yet.
- Protocol v2 frozen (`code/protocols/protocol_v2.md`, `splits_v2.json`): SEED-IV, 12 train / 2 validation / 1 test subjects, different sessions per set, 135 runs per configuration. Validation chooses epoch, hyperparameters and architecture; confidence intervals and tests use the 15 test subjects only.
- Exp05 (stimulus component statistics): dead end, idea dropped.
- **Encoder choice for both modalities is finished (confirmed by the user):**
  - EEG: EEG-1, MLP (310 → 128 → 64, LayerNorm, GELU, dropout 0.3), `code/src/models/eeg_enc.py`. See `encoder_eeg.md`.
  - EM: MLP encoder, `code/src/models/em_enc.py`.
  - Fusion: concatenation, `code/src/models/fusion.py`.
  - Backbone config: `code/configs/eeg1_mlp_em.yaml`.
  - Test macro-F1, arm U, 15 subjects: EEG-1 + EM 60.5; EEG-2 59.0; EEG-3 56.1; logistic EEG+EM 57.5. Validation at the chosen epochs: 68.3 / 66.9 / 64.1 / 58.0.

**Open**
- Setting of our method: UDA (tentative) or source-free. Depends on whether stage 2 uses source data. `CLAUDE.md` still says source-free.
- About 43 uncommitted changes in git (dataloader, models, trainer, evaluation, configs, scripts, tests, `encoder_eeg.md`; deleted v1 CSMM results).
- Baselines still to be adapted to protocol v2.

**Next**
1. Commit the 2026-12-26 work.
2. Settle UDA vs source-free.
3. Build the adaptation method on the EEG-1 + EM backbone; write `ideas/plan_final.md`.

**Watch out**
- Do not run many GPU and CPU jobs at once on this machine: the first EEG-3 GPU job hung, and the second stopped with CUDA out of memory, while 9 processes ran together.

---

## 2026-12-26, later: experiment `sample1.md` (subject mixing)

**Done**
- Version B of `sample1.md` (training samples = average of k in {1, 2, 4} training persons at the same clip and window, weights 4 : 6 : 1) trained and scored: config `code/configs/eeg1_mlp_em_mix.yaml`, outputs `code/outputs/eeg1_mlp_em_mix/`. Version A is the existing `eeg1_mlp_em`.
- Result, arm U test macro-F1: B 61.6 vs A 60.5, +1.14 [0.29, 1.99], p = 0.041, 10 of 15 persons better. Validation also higher (69.1 vs 68.3). Inflation unchanged. Details in `logs/decisions.md`.

**Open**
- Whether mixing becomes part of the backbone (user's decision).
- Questions on `sample1.md` left for the user: the network in its section 3 differs from the backbone; the weights 4 : 6 : 1; no z-score after mixing; no stated rule for "improvement".
- Code changes not committed yet (mix module, `window` field, tests, config).

**Next**
1. User decides on mixing; then commit.
2. Settle UDA vs source-free; write `ideas/plan_final.md`.

---

## 2026-12-26, later: epoch choice by validation loss vs macro-F1

**Done**
- Loss stored per run (cross-entropy sum and window count); `scripts.evaluate --by loss`, `scripts.compare --by loss`. A and B rerun, counts identical to before. 59 tests pass.
- Result: the validation loss is lowest at epoch 1 almost always, so the loss choice means "epoch 1". Details and numbers in `logs/decisions.md`.

**Open**
- Which criterion protocol v2 keeps (user). The B - A conclusion of `sample1.md` flips sign with the criterion.
- Over-confidence: validation loss triples between epoch 1 and 100 while F1 is flat.
- Nothing committed since `6765f3e`.

---

## 2026-12-26, later: learning rate 3e-4 and 1e-4 on version A

**Done**
- `configs/eeg1_mlp_em_lr3e-4.yaml`, `configs/eeg1_mlp_em_lr1e-4.yaml` trained, validation scored (test closed). Result in `logs/decisions.md`: lower lr moves the loss minimum later (epoch 1 -> 2 -> 6) but the F1 plateau stays near 61.

**Open**
- User decides: lr (1e-3, 3e-4, 1e-4) and epoch criterion (F1 or loss); then whether to open test.
- Over-confidence after the loss minimum is not solved by lr (candidates: label smoothing, stronger weight decay, lr decay).

**Watch out**
- Two background CPU jobs (3 processes each) were stopped by Claude Code for low system memory, after they had finished. Free RAM was 5.3 of 15.2 GB afterwards, with Chrome and other apps open.

---

## 2026-12-26, later: lr and criterion fixed

**Done**
- Epoch choice: validation macro-F1 (unchanged). Learning rate: 1e-4 (amendment in `ideas/amendments.md`). Backbone config: `code/configs/eeg1_mlp_em_lr1e-4.yaml`.

**Open**
- Test of the lr 1e-4 backbone not opened.
- `sample1.md` (mixing) was compared at lr 1e-3 only; needs a rerun at 1e-4 to decide on mixing.
- lr may be tuned later (at most 3 values).
- Nothing committed since `6765f3e`.

---

## 2026-12-26, later: z analysis of `sample1.md` at lr 1e-4

**Done**
- A and B at lr 1e-4 trained with weights (`code/outputs/eeg1_mlp_em_lr1e-4/`, `code/outputs/eeg1_mlp_em_mix_lr1e-4/`). Analysis script `code/scripts/analyze_z.py`, measures in `code/src/evaluation/z_analysis.py`, results in `code/outputs/analysis_z/`.
- Q1 (main): does not hold, B puts the new person slightly farther (r 1.075 vs 1.063). Q2 (exploratory): clip probe 43-44% in both, chance 16.7%. Validation F1: B 65.7 vs A 65.6.

**Open**
- Mixing (`sample1.md`) is not adopted unless the user decides otherwise; sample 2 is the next option (user).
- Test of the lr 1e-4 configurations still closed.
- Nothing committed since `6765f3e`.

---

## 2026-12-26, later: options for sample 2 (discussion, nothing run)

**Reading of the z analysis**
- r near 1 in both networks: on unseen clips the 12 training persons are about as spread as the new person, so the obstacle is that everyone responds differently to a new clip, not that the new person is an outlier.
- Mixing at the same clip adds no loss that pulls persons together, shrinks the person part of the input by about sqrt(k) (train-test mismatch), and keeps the clip-specific shared response (probe 44%, chance 16.7%).

**Options proposed to the user (suggestions, not a plan; formal ideas belong to `/former`)**
1. Mix across clips of the same emotion (person a, clip c1 with person b, clip c2, same label); smallest change to `code/src/dataloader/mix.py`. Recommended as sample 2.
2. Sample 1 with the variance restored (deviation from the clip mean times sqrt(k)): a check of why sample 1 failed.
3. Clip mean of c plus the deviation of another person at another clip c'.
4. Supervised contrastive loss, positives = different persons, same emotion, different clips (same-clip positives would strengthen the clip trace); needs `losses/` and a weight to try.

**Next**
- User chooses the option and who writes `sample2.md`. Measures Q1 and Q2 and `code/scripts/analyze_z.py` are reused as fixed.
- Still open: test of the lr 1e-4 configurations closed; nothing committed since `6765f3e`.

---

## 2026-12-26, later: sample 2, option 1 (mix across clips of the same emotion)

**Done**
- `mix_across_clips` (`code/src/dataloader/mix.py`), config `code/configs/eeg1_mlp_em_mixclips_lr1e-4.yaml`, outputs `code/outputs/eeg1_mlp_em_mixclips_lr1e-4/`, z analysis in `code/outputs/analysis_z/`. 65 tests pass.
- Validation U: 65.97 vs A 65.56 (+0.4, 10/15 better, descriptive). Q1: not closer (r 1.071 vs 1.063). Q2: clip probe unchanged (44.8% vs 44.1%).

**Open**
- User decides: open test for option 1 vs A, try options 2-4, or stop the mixing line.
- Nothing committed since `6765f3e`.

---

## 2026-12-27: check of point 1 for the two-stage idea (stage 2 = per-person f towards the group)

**Role:** Claude acts as reviewer and guide of the experiments (user, 2026-12-27).

**Done**
- `code/scripts/check_stability.py`, helpers `code/src/evaluation/stability.py`, tests `code/tests/test_stability.py`. Plan fixed in `logs/decisions.md` before the run.
- Result: in z, a ridge map learned on the target's session i brings the target on session j closer to the group (r 1.063 -> 0.840, 15/15; shuffled-clip control 1.253). A shift does not (3.6% of the deviation). In the input, the gain is mostly shrinkage.

**Open / next**
- Does f(z) raise emotion recognition? Proposed test on validation persons only.
- f uses the clip timing of session i (pairs windows with the group at the same clip and window): user to decide whether that counts as unlabelled data; alternative without timing (distribution matching).
- Test of lr 1e-4 configs closed; nothing committed since `6765f3e`.

---

## 2026-12-27, later: stage-2 test on validation persons

**Done**
- `code/scripts/check_stage2_val.py`, `Coral` in `code/src/evaluation/stability.py` (tested). Plan fixed before the run.
- Validation macro-F1 of validation persons: none 60.4, ridge with clip timing 61.8 (+1.4 [-0.4, +3.6], 9/15: rule not met), CORAL 57.5 (-2.9, worse for 14/15). The ridge gain comes from 2 persons (9 and 15) with the lowest F1 before f.

**Reading**
- Point 1 holds geometrically, but the stage-2 map as built does not reliably improve recognition. Possible next steps: a map trained jointly with the classifier rather than a separate ridge, a selective stage 2 for persons far from the group (needs a label-free rule fixed in advance), or a constrained map (rotation only).

**Open**
- User decides the next step. Test closed; nothing committed since `6765f3e`.

---

## 2026-12-27, later: stage 2 with a rotation (Procrustes)

**Done**
- `Procrustes` in `code/src/evaluation/stability.py` (tested); `check_stage2_val.py --tag _rotation`.
- Validation macro-F1: none 60.40, rotation 61.45 (+1.05 [-0.18, +2.45], 11/15 better; rule narrowly not met), ridge 61.80.

**Open**
- Next options: selective stage 2 with a label-free rule fixed in advance; f learned jointly with the classifier. User decides. Test closed; nothing committed since `6765f3e`.

---

## 2026-12-28: network G (trained only on 6-of-12 averages) and the two-stage design

**Done**
- Config `code/configs/eeg1_mlp_em_avg6_lr1e-4.yaml`, script `code/scripts/check_g.py`. Plan and rule fixed in `logs/decisions.md` before the run.
- Result (validation only): ceiling on 12-person averages G 85.5 vs A 81.3; single validation persons G 53.4 vs A 60.4; G + rotation 54.1. Main rule failed: G + rotation - A = -6.3 [-9.0, -3.4], 2/15 better.

**Reading**
- Stage 1 on clean averages + stage 2 rotation does not work: the rotation cannot remove a person's own variation, which is what separates 60 from 81.
- The two-stage line (stage 2 as a separate map) is closed as tested: ridge, rotation, CORAL on A, and rotation on G.

**Open**
- Next direction (user). Test closed; nothing committed since `6765f3e`.

---

## 2026-12-28, later: fit halves (window fit to the group vs network confidence)

**Done**
- `code/scripts/check_fit_halves.py`; plan in `logs/decisions.md` before the run. Network A, validation persons on session j.
- High - low macro-F1: EEG fit (Pearson) +16.1, EM fit +6.0, confidence +18.6; Euclidean distance about +2 (not significant). Within a clip: all below +1.

**Key finding**
- Predictions are per clip: 97% of a clip's windows get the same label, 57% of clips are >= 90% right and 36% <= 10% right. Windows of a clip are nearly identical (de_LDS smoothing). Effective sample = 24 clips per person and session. This explains fast fitting, clip memorisation, and why window-level mixing changed little.
- A clip is classified right when the person's EEG pattern correlates with the group's; the size of the deviation does not matter. Confidence and fit are nearly independent signals.

**Open**
- Next direction (user). Test closed; nothing committed since `6765f3e`.

---

## 2026-12-28, later: `exp_phan_rieng.md` (does the personal part carry emotion?)

**Done**
- `code/scripts/run_phan_rieng.py`, helpers `code/src/evaluation/personal_part.py`, tests `code/tests/test_personal_part.py`. Outputs `code/outputs/analysis_phan_rieng/`.
- EEG + eye, clip accuracy (chance 25): Rieng 64.8 within a session (A), 63.4 across sessions (B), p = 0.005 both; Chung 85.2 / 90.5; Goc 69.6 / 74.4. Rule of the file: personal way exists and is stable across days -> shifting idea keeps its basis.

**Open**
- Proposed check: is Rieng a linear map of the shared signal (remove a multivariate ridge prediction of x from all of g, then decode again)? Decides whether an f learned without labels can recover it.
- Code style: user wants compact analysis code (memory `compact-code`). Test closed; nothing committed since `6765f3e`.

---

## 2026-12-28, end of session: where to start next time

**State**
- Protocol: v2 + `ideas/amendments.md` (lr 1e-4). Epoch chosen on validation macro-F1 (per person, mean of 2). Test closed for every lr 1e-4 configuration.
- Backbone: `code/configs/eeg1_mlp_em_lr1e-4.yaml` (EEG-1 MLP + EM MLP + concat), weights saved.
- Lines closed with evidence: subject mixing (sample 1, sample 2 option 1), network G (averages only), stage 2 as a separate map (ridge, rotation, CORAL). Main reason found: predictions are per clip (24 clips per person and session), and a single person's own variation, not the alignment, limits the score (81 on 12-person averages vs 60 on one person).
- Latest result: `exp_phan_rieng.md` -> the personal part carries emotion (EEG + eye 64.8 within a session, 63.4 across sessions, p = 0.005), stable across days.

**First thing next session**
1. User decides on the proposed check: ridge on the whole g instead of per feature, then decode Rieng again (is the personal part a linear map of the shared signal?). Script to extend: `code/scripts/run_phan_rieng.py`.
2. Commit: nothing committed since `6765f3e`; all code, configs, logs and small outputs of 2026-12-26 to 28 are uncommitted.

**Working agreements (also in memory)**
- Claude acts as reviewer and experiment guide; plan and pass rule written in `logs/decisions.md` before each run.
- Analysis code as compact as possible.
- Run at most 4 CPU processes at once (low memory stopped jobs once).

---

## 2026-12-28, evening: RiengR (is the personal part a linear map of the group signal?)

**Done**
- `personal_part_ridge` (closed-form LOO ridge from all group features), kind RiengR in `code/scripts/run_phan_rieng.py`; outputs `code/outputs/analysis_phan_rieng_v2/`. One BLAS thread per process (4 processes with many threads ran ~10x slow; first run stopped).
- EEG + eye RiengR: 36.4 within a session, 25.0 (chance) across sessions. Eye alone keeps 37.4 across sessions (p 0.005).
- Reading: the personal way is mostly a person-specific linear recoding of the shared signal, stable across days -> a per-person linear map fitted without labels (clip timing) has room in principle; what defeats it is not the map family.

**Open**
- Why window-level stage-2 ridge (x -> group) gained only +1.4 while the clip-level map explains almost all personal information: candidates are window noise and the classifier reading mapped data. Possible next: stage 2 at clip level on val persons.
- Eye-only personal part across days: not explained by the group; dilution in EEG + eye untested.

---

## 2026-12-28, late: emotion-level shift ceiling (user's design)

**Done**
- `code/scripts/check_level_shift.py`; output `code/outputs/analysis_z/level_shift_eeg1_mlp_em_lr1e-4/`.
- Network A, val persons: macro-F1 60.40 -> 67.86 with labelled level shift (+7.46 [+3.69, +11.32]); clip accuracy 61.6 -> 68.0; shuffled labels 37.8.
- Reading: even the labelled ceiling of a level-alignment f stays near 68; the limit is clip-to-clip spread within an emotion of one person.

**Open**
- Next decision is the user's: what to make of the ~68 ceiling (per-clip spread) for the method direction.

---

## 2026-12-28, late: label-free level shift (user's design)

**Done**
- `code/scripts/check_level_shift_free.py`; output `code/outputs/analysis_z/level_shift_free_eeg1_mlp_em_lr1e-4/`.
- vs none 60.40 (macro-F1): hard -0.64, soft +0.16, soft + voice -0.75, voice with true labels -0.98; none significant above 0.
- Reading: self-labelled levels only confirm A; the 12-voice basis cannot express the person's offset (fails even with true labels, where the free shift gave +7.46).

**Open**
- Not measured: how much of L - M the voice mix fits (R2), and on which day (i vs j) it fails. User decides the next step.

---

## 2026-12-28, late: cross-labelled shift (user's design)

**Done**
- New model `eeg_only` (`src/models/model.py`), configs `eeg1_only_lr1e-4`, `em_only_lr1e-4` (seed 0, weights saved, cuda). Script `code/scripts/check_cross_shift.py`; output `code/outputs/analysis_z/cross_shift/`.
- vs A seed 0 unshifted (61.22): cross -5.69, self -1.51, ceiling +7.04. EEG-only 52.1, eye-only 58.5 clip accuracy; errors nearly independent (phi 0.08), both wrong on 21.8% of clips.
- Reading: label-free level shifting fails because any label estimate below ~70% correct makes the shift harmful; the near-independent single-modality errors are the more promising lead (per-clip modality choice).

**Open**
- User decides: keep pursuing a label-free shift, or turn to choosing EEG vs eye per clip.

---

## 2026-12-28, late: pair AUC within a person

**Done**
- `code/scripts/check_pair_auc.py`; output `code/outputs/analysis_z/pair_auc/`.
- Same vs different emotion among one person's 24 clips (cosine, centred): raw EEG 67.7, eye 74.7, EEG + eye 69.5, z of A 75.6; group mean 75-79; order control 52.9.

**Open**
- Proposed: label-free per-person clustering of z (4 clusters), then name clusters by A's pooled softmax; tests whether pooling same-emotion clips of one person recovers some of the averaging gain.

---

## 2026-12-28, late: pair AUC 2 (user's design)

**Done**
- `code/scripts/check_pair_auc2.py`; output `code/outputs/analysis_z/pair_auc2/`.
- Within a person 76.0 vs between persons 64.7 (+11.3); without neutral 72.8; neutral 84, fear 84, sad 65, happy 68; clips A misses still 69.6 (right 78.1).

**Open**
- Per-person clustering / pooling test (label-free), proposed twice, not yet asked for.

---

## 2026-12-28, late: label-free pooling within a person (user's design)

**Done**
- `code/scripts/check_pooling.py`; output `code/outputs/analysis_z/pooling/`.
- beta 0.6 (fixed): raw-x pooling vs one label per clip +0.97 macro-F1 [-0.47, +2.38], +1.93 clip accuracy [+0.59, +3.22]; z-branch pooling -0.53; shuffled S -8.0. beta 0.3 would give +1.46 (not to be used for choice).
- Pooling helps fear and neutral, hurts sad.

**Open**
- User decides the next step. Candidates: per-emotion handling of loose emotions (sad, happy); combining pooling with modality choice per clip.

---

## 2026-12-29: HADUA with and without alignment, ready for Kaggle

**Done**
- `code/baselines/HADUA/run_seed4.py`: `--no-align`, `--save-model`, `--pack`; two Kaggle scripts `kaggle_align.py`, `kaggle_noalign.py` (405 runs each, seeds 0-2). Checked locally with 2 epochs: with alignment identical to the earlier smoke run, alignment losses 0 without it, saved weights give the saved predictions back.
- Rule for reading the result fixed in `logs/decisions.md` before the run.

**Next**
1. User runs both scripts on Kaggle, puts `hadua_align/` and `hadua_noalign/` into `code/outputs/`.
2. Compute G_S, G_U and D as fixed.

---

## 2026-12-30: shared and personal emotion response per feature (user's design)

**Done**
- `code/scripts/check_beta.py` (30 s); output `code/outputs/analysis_beta/` (`summary.txt`, `sets.csv`, `features.csv`, `K.npz`). Plan and rules in `logs/decisions.md` before the run; formulas checked on made-up data.
- Own / shared: EEG 0.327 / 0.255, eye 0.329 / 0.517. Pupil is mostly shared; gamma, delta, saccade mostly own. 61 features with shared near 0 and own large, many at the frontal pole and in gamma.

**Open**
- Own = different pattern or only different strength: not separated. Whether the frontal-pole and gamma part is ocular or muscle activity: not tested.
- HADUA with / without alignment: waiting for the Kaggle outputs.
- Not committed: `check_beta.py`, logs.

---

## 2026-12-30, later: own response from network A's guesses (user's design)

**Done**
- `code/scripts/check_beta_guess.py` (2 min); output `code/outputs/analysis_beta_guess/` (`summary.txt`, `per_person.csv`, `guesses.npz` = clip guesses of A on validation persons, reusable).
- Without labels, A's guesses recover about 40% of the own part (EEG 0.40 [0.20, 0.57], eye 0.40 [0.16, 0.67]), 51% / 45% with the 12 most confident clips; the shared part is recovered about fully.

**Open**
- Persons with low accuracy seem to get little (ratio about 0.17-0.19 against 0.63-0.69): exploratory, 7 against 7 persons.
- Not measured: whether using the recovered part raises recognition. Earlier label-free shifts did not (2026-12-28).
- Not committed: `check_beta.py`, `check_beta_guess.py`, logs.

---

## 2026-12-30, later: bending a person's table to the group template (user's design)

**Done**
- `code/scripts/check_beta_shape.py` (1 min); output `code/outputs/analysis_beta_shape/`. Orthogonal Procrustes per band / eye group, two uses of the rotation.
- Bending lowers the correlation with the person's own table on another day (EEG 0.469 -> 0.354, eye 0.590 -> 0.470) and removes most of the own part; no set passes.

**Open**
- Same question with noisy tables from A's guesses (not tested).
- Not committed: `check_beta.py`, `check_beta_guess.py`, `check_beta_shape.py`, logs.

---

## 2026-12-30, later: mixing the own part into the shared table (user's design)

**Done**
- `code/scripts/check_beta_mix.py` (35 s); output `code/outputs/analysis_beta_mix/`. Nearest row by cosine on day t; a chosen on the training persons.
- Macro-F1: shared 52.0, + own true 64.3 (+12.3), + own from A's guesses 55.8 (+3.8), + other person's 53.1 (+1.1, not significant). Network A 60.7.

**Open**
- The guessed own part helps the nearest-row classifier, not yet A. Next candidate: add the table score to A's own prediction on day t.
- Not committed: `check_beta.py`, `check_beta_guess.py`, `check_beta_shape.py`, `check_beta_mix.py`, logs.

---

## 2026-12-30, later: table reader added to network A (user's design)

**Done**
- `code/scripts/check_beta_add.py` (16 s); output `code/outputs/analysis_beta_add/` (`grid.npz` = scores for every w and a).
- Macro-F1: A 60.7; + shared 61.2; + shared + own guessed 62.0 (+1.29 [+0.71, +1.88]); other person's guess 61.2; own true labels 70.5. (2) - (1) +0.83 [+0.05, +1.58].

**Open**
- Gain is small (13% of the ceiling). What limits it is the quality of the guesses. Candidates: a second round (redo the table from the improved scores), then confirmation on unused data.
- Not committed: five `check_beta*.py` scripts, logs.

---

## 2026-12-30, later: two linear encoders (user's design)

**Done**
- `code/scripts/train_two_encoders.py` (90 s for three learning rates at once, GPU); output `code/outputs/two_encoders/`.
- Macro-F1: full 53.0, no personal branch 53.9, personal weights fixed 52.6, network A 60.7. a - b -0.99 [-2.60, +0.75], a - c +0.34 [-0.14, +0.80]: the personal branch does not help in this form, at any of the three learning rates.

**Open**
- Not tested: the same personal branch on top of network A's encoders or guesses.
- Not committed: `check_beta*.py` (5), `train_two_encoders.py`, logs.

---

## 2026-12-30, later: networks that compare two clips of one person (user's design)

**Done**
- `code/scripts/train_pairs.py` (20 s for three learning rates at once, GPU); output `code/outputs/pairs/`.
- Pair AUC on unseen clips: raw cosine 75.97, 10 group weights 76.68 (+0.71 [+0.24, +1.19]), small encoder 76.82 (+0.85 [-0.24, +1.98]). The encoder remembers clip pairs (+2.99 [+2.15, +3.88] more gain on seen clips).

**Open**
- Not tested: whether the 10 weights improve pooling or the reader added to A.
- Not committed: `check_beta*.py` (5), `train_two_encoders.py`, `train_pairs.py`, logs.

---

## 2026-12-30, later: HADUA with and without alignment, analysed (user's design)

**Done**
- Kaggle weights in `code/baselines/HADUA/*.zip` (not in git). `code/scripts/extract_hadua.py` (25 s) -> `clips.npz`; `code/scripts/check_hadua_align.py` (2 min) -> `code/outputs/analysis_hadua/summary.txt`.
- Alignment gains +6.5 macro-F1 on seen clips and +2.9 on unseen ones (difference +3.6 [+2.0, +5.2]). On unseen clips simple label balancing gives +1.5 of the +2.5 clip-level gain; on seen clips only +1.8 of +6.7.
- Alignment does not measurably remove personal information; the network does (per-person logistic 70.7 on x, 55.5 / 54.4 on the features). Clips broken by alignment have neighbours of the same person that mostly carry the right emotion.

**Open**
- Not committed: `check_beta*.py` (5), `train_two_encoders.py`, `train_pairs.py`, `extract_hadua.py`, `check_hadua_align.py`, logs.

---

## 2026-12-30, later: where information is lost, and the neighbours' guesses (user's design)

**Done**
- `code/scripts/check_info_loss.py` (2.5 min) -> `code/outputs/analysis_hadua/info_loss.txt`.
- Per-person logistic: x 70.7, HADUA untrained 63.2, trained 55.5 / 54.4, network A untrained 60.0, trained 65.4. HADUA's training removes information about the person, A's training does not.
- Clips HADUA gets wrong in both versions: the 3 most similar clips are guessed as the same wrong emotion (32-34%) as often as the true one (34-37%). Clips broken by alignment: the neighbours' guesses favour the true emotion (42 against 30%).

**Open**
- Idea, not tested: accept a change made by alignment only if the guesses of the neighbours support it.
- Not committed: `check_beta*.py` (5), `train_two_encoders.py`, `train_pairs.py`, `extract_hadua.py`, `check_hadua_align.py`, `check_info_loss.py`, logs.

---

## 2026-12-30, later: choosing between HADUA with and without alignment (user's design)

**Done**
- `code/scripts/check_choose.py` (8 s) -> `code/outputs/analysis_hadua/choose.txt`.
- Macro-F1: with alignment 62.1, mean probability 62.8, three most similar clips 63.2 (+1.10 [+0.49, +1.73]), three random clips 59.9, ceiling 71.7. Similar - averaging +0.38 [-0.17, +0.97].

**Open**
- Label-free uses of the person's own clips all end near +1 macro-F1 (three designs). Decision for the user: a few labelled clips per person, or confirmation on another data set.
- Not committed: `check_beta*.py` (5), `train_two_encoders.py`, `train_pairs.py`, `extract_hadua.py`, `check_hadua_align.py`, `check_info_loss.py`, `check_choose.py`, logs.

---

## 2026-12-30, late: rough semi-supervised method (user's design)

**Done**
- `code/scripts/check_semi.py` (pair model retrained as in `train_pairs.py`, with its bias); output `code/outputs/analysis_semi/`.
- Clip macro-F1 on 20 unseen clips: A 60.1, labelled shift 61.1, pair cost 63.6, both 63.6, shuffled pairs 60.3, balanced 66.8 (reference).
- Rule met (d - b +2.47, d - shuffled +3.25), but the gain comes from the pair cost alone (d - c -0.08); the labelled shift adds nothing.

**Open**
- User decides: drop the shift term, or make it useful; whether a balance prior is allowed in the method.

---

## 2026-12-30, late: semi additions (user's design)

**Done**
- `code/scripts/check_semi2.py` (shares `prepare`, `solve` with `check_semi.py`); output `code/outputs/analysis_semi2/`.
- c - c0 (pinning 4 clips) +1.90; wider shift grid: d - b +3.06, d still equals c; HADUA 62.4 -> 64.4 with the pair cost (+2.0, 13/15), 67.9 with balancing.

**Open**
- The shift term is dead at every setting; the pair cost with anchors is the working part, on A and on HADUA. User decides the next step.
- Not committed: check_semi.py, check_semi2.py, logs (and earlier check_beta*.py etc. from other sessions).

---

## 2026-12-30, late: c with group graphs and personal S (user's design)

**Done**
- `code/scripts/check_semi3.py` (setup of `check_semi.py` gained `extra=True`); output `code/outputs/analysis_semi3/`.
- Pre-check: a person's S is stable across days (1.06-1.26 times closer than another person's).
- vs c: groups -2.98, persons +0.33 (11/15; +0.67 over shuffled pi), both -2.32.

**Open**
- Groups would need learned weights (as in the pair model), not equal ones. Personal S helps little; next step is the user's.
- Not committed: check_semi*.py, logs.

---

## 2026-12-30, afternoon: c-learn and the "align" experiment part 1

**Done**
- `crossfit_a.py` (540 nets, A's guesses for training persons), `check_semi_learn.py`: c-learn ~ c-persons; own true S ceiling only +0.56 over c.
- `check_align.py` part 1 (seed 0): fine-tuning A with 16 + 4 true labels gives +7.4 hidden-clip macro-F1 over baseline 0; alignment costs (position, shape) add ~0 over teach only.

**Open**
- Part 2 (real, 4 pins, T from c) and the self-guess control: not run; the user decides (gate passed, but align = teach).
- Grid edge: lambda1 1 and 20 epochs best.
- Not committed: check_semi*.py, crossfit_a.py, check_align.py, logs.

---

## 2026-12-31: protocol v3 and HADUA under it

**Done**
- Protocol v3 (user): source 14 persons x 2 days, no validation, last epoch, clip macro-F1, 5 seeds, SEED-V as the final check. v2 is in `code/protocols/archive/`.
- HADUA compared with its paper: loss and architecture agree; the classifier is untrained and the attention weights are always 1 (`code/baselines/HADUA/DEVIATIONS.md`).
- `run_seed4.py` rewritten for v3, classifier trained at 5e-3, `--seen` = original one-day setup; `PROTOCOL.md` added, upstream README merged into `DEVIATIONS.md`. 5 tests pass.

**Next**
- Kaggle: classifier trained against untrained, seed 0, 2 x 45 runs (cell in `DEVIATIONS.md`, rule in `logs/decisions.md`). Then seeds 1-4 of the trained version.

**Watch out**
- `src/dataloader/splits.py` still looks for `protocols/splits_v2.json`: `load_splits()` fails, and with it training, evaluation and most `check_*.py` scripts. `src` has no v3 split yet.
- Open: how network A chooses its epoch without a validation set; the "target statistics" table of v3.
- `code/baselines/HADUA/paper/` holds an IEEE PDF and is not ignored: do not add it to the public repository.
- Not committed: `check_*.py`, `crossfit_a.py`, `extract_hadua.py`, `train_pairs.py`, `train_two_encoders.py`.
