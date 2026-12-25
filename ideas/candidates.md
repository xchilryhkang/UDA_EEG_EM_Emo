# Candidate ideas (divergence)

Former, 2026-12-22. Inputs: `literature/report.md`, `literature/gaps.json`, core notes, `papers.jsonl`. **Human pick: (pending)**

## How novelty was checked

| Source | Status |
|---|---|
| Local (`papers.jsonl`, `notes/`) | Done, all candidates. |
| Semantic Scholar (skill script) | **Failed.** All 33 runs (11 candidates x 3 phrasings) returned HTTP 403: the key in `.env` is rejected. This is not evidence of novelty. |
| OpenAlex, title + abstract, 2022 on (fallback) | Done, 2 to 6 queries per candidate, sorted by date and by relevance. Two queries hit a rate limit and were redone. A few narrow queries returned 0 hits; those count as failed. |
| Web search (fallback) | 11 topic searches covering C1, C3, C5, C6, C7, C8, C9. **C2, C4, C10 and C11 have no dedicated web search**, so their verdicts rest on local + OpenAlex. |

Raw results: `ideas/_work/former/novelty/`. "No match" below means no match in these sources, not proof of novelty.

**Close papers that could not be read** (publisher blocks or no abstract). Their overlap is an open risk:
- `cui2026-shared`: "Shared experimental materials inflate and reorder cross-participant decoding benchmarks" (bioRxiv, 10.64898/2026.10.07.757228). Abstract only. It covers 15 EEG, fMRI **and eye-tracking** datasets, and the literature stage had screened it out ("skip"). It weakens G7's claim that the shortcut is unmeasured for eye movements. Matters for C3.
- `zhou2026-multimodal`: continual TTA for brain tumour segmentation with missing modalities (Information Fusion, 10.1016/j.inffus.2026.105023). Title only. Matters for C1.
- "Protocol-aware reliability fusion for cross-subject multimodal emotion recognition" (BSPC, 10.1016/j.bspc.2026.111937). Title only, not in `papers.jsonl`. Matters for C2 and C6.
- `latif2026-crosssubject`: protocol-normalised review and meta-analysis (Neurocomputing, 10.1016/j.neucom.2026.135987). Title only. Matters for C6.

## Assumptions behind the scores

- **Compute:** CLAUDE.md gives no compute budget. Feasibility assumes this machine's GPU (RTX 3060 Laptop, 6 GB) and small models on the released DE and eye-movement (EM) features. Please confirm.
- **Data:** `code/data/` is empty. All candidates assume access to the SEED-family EEG and EM features.
- **Clips per session:** SEED repeats the same 15 clips in all three sessions (shi2026-contextaware). SEED-IV has 72 distinct clips over 3 sessions and SEED-VII has 80 distinct clips over 4 sessions (chen2026-beyond). SEED-V has 15 clips per session; whether they differ between sessions was not confirmed.
- Scores are 1 to 10: Int = interestingness, Nov = novelty, Feas = feasibility, Fit = fit to IEEE TAFFC. They are my judgement before any experiment.

## Ranking

| Rank | Candidate | Kind | Gaps | Int | Nov | Feas | Fit | Sum |
|---:|---|---|---|---:|---:|---:|---:|---:|
| **1** | **C9 Calibrate once, then go without the eye tracker** | new setting + method | G1, G2, G7, G11 | 8 | 7 | 8 | 8 | 31 |
| **2** | **C1 Source-learned anchor for fully missing EM** | new method | G1, G2, G11 | 7 | 6 | 8 | 8 | 29 |
| **3** | **C3 Does adaptation learn the subject or the film?** | analysis of a shared assumption | G7, G6, G1 | 8 | 6 | 8 | 7 | 29 |
| 4 | C2 Which label-free reliability signal is valid for EEG + EM? | analysis of a shared assumption | G3, G4 | 6 | 6 | 9 | 7 | 28 |
| 5 | C8 Role-switching co-teaching between EEG and EM | combining two lines | G3, G11, G1 | 6 | 5 | 8 | 6 | 25 |
| 6 | C4 Eye-tracker failure benchmark for source-free adaptation | better evaluation | G8, G4, G1 | 6 | 5 | 8 | 6 | 25 |
| 7 | C5 Trial-structured online adaptation | new setting + method | G9 | 6 | 5 | 8 | 6 | 25 |
| 8 | C11 EM feature-group gating at test time | new method | G3, G8 | 5 | 6 | 8 | 6 | 25 |
| 9 | C7 Label-free model selection for EEG + EM adaptation | better evaluation | G5 | 6 | 5 | 8 | 5 | 24 |
| 10 | C10 Backpropagation-free EEG + EM adaptation | efficiency | G10 | 5 | 4 | 9 | 5 | 23 |
| 11 | C6 Protocol audit of the 10 to 25 point gap | better evaluation | G5, G6 | 6 | 3 | 8 | 5 | 22 |

None fails feasibility under the assumed compute.

## Recommended top 3

### C9. Calibrate once, then go without the eye tracker

- **Idea:** A new subject records one short *unlabelled* session with EEG and EM. A source-free procedure uses that subject's own EM to supervise their EEG branch, and the model then runs on EEG alone in later sessions.
- **Why it is interesting:** It gives a realistic middle case between "EM always there" and "EM never there". GRACD reports that EM transfers across subjects better than EEG under LOSO (hu2026-gracd), so EM may be the better pseudo-label source exactly when a new subject arrives. On SEED-IV and SEED-VII, later sessions use different clips, so the calibration gain is tested on clips the subject did not see during calibration. Source training must also hold those clips out for a fully clip-disjoint test.
- **Closest work and difference:**
  - kan2026-cmcrd: distils EM into EEG with *labelled source* subjects and never adapts to the target.
  - wang2026-ufama: cross-modal distillation on target samples, but UDA with source data, and EM present at test.
  - wu2026-aligning (GUARD): target has no EM at all, and source data are used throughout training.
  - ramazanova2025-test (MiDl): adapts on complete samples and predicts on incomplete ones, including a long-term variant, but for audio-video with no subject shift. **This is the nearest in mechanism.**
- **Novelty verdict:** Likely novel as a setting for EEG + EM (local, OpenAlex, web: no match). The mechanism alone is not novel.
- **Main risk:** Own-subject EM may add little over ordinary EEG-only adaptation on the same calibration session. This is a cheap first check and a clean falsifier. Session drift may also erase the gain.

### C1. Source-learned anchor for fully missing EM

- **Idea:** When a target subject has no EM at all, replace the "complete target samples" that current methods rely on with an anchor learned at source time (an EEG-to-EM latent predictor with calibrated uncertainty), shipped with the model and used by a teacher-student scheme to filter pseudo-labels.
- **Closest work and difference:**
  - wu2026-aligning (GUARD): same missing-EM case and a similar EEG-to-EM generator, but it needs source data during adaptation.
  - ramazanova2025-test, chen2026-testtime, li2026-calibrating, aslam2026-ttsdfar: source-free, but rely on complete target samples for all or part of the method.
  - mohapatra2026-sourcelearned (CARAT): also carries source-learned knowledge to test time, but as a per-modality reliance profile for omitting or attenuating streams, not for predicting the missing one.
  - nguyen2026-up2d: uncertainty-gated teacher, single modality, segmentation.
- **Novelty verdict:** Moderately novel (local, OpenAlex, web: no exact match; zhou2026-multimodal unread).
- **Main risk:** A reviewer may see it as "GUARD without source data". The predicted EM is a function of EEG, so it adds no new target information; it can only act as a regulariser. It must beat EEG-only SFDA (SHOT, ProDG-style) and a modality-dropout source model.

### C3. Does adaptation learn the subject or the film?

- **Idea:** Measure how much of the gain from source-free adaptation, for EEG, EM and EEG + EM, survives when adaptation clips, test clips and source clips are disjoint. Then test whether adaptation amplifies the stimulus shortcut.
- **Closest work and difference:**
  - xu2026-how, chen2026-beyond, gerster2026-stimulus: measure the shortcut for *trained encoders*, EEG only, with no target adaptation.
  - shi2026-contextaware: reports unseen-clip accuracy for EEG + EM (EM models lose 10 to 14 points, EEG alone 1.6 to 3.2), without adaptation.
  - cui2026-shared: covers eye-tracking datasets; the abstract mentions no adaptation to the test subject.
- **Novelty verdict:** Moderately novel. The shortcut itself is known; its effect on *adaptation gains* was not found in any source (local, OpenAlex, web).
- **Main risk:** cui2026-shared may already cover part of it and must be read first. Few clips per class give wide confidence intervals. It is an analysis paper, so it may need a method component for TAFFC.

**My recommendation is C9.** It is the most distinct from GUARD, has a clear practical story, and fails cheaply if it is wrong. C3's clip-disjoint protocol can serve as its evaluation, and C1 is a natural fallback because it is the same problem with no calibration session.

## Other candidates

### C2. Which label-free reliability signal is valid for EEG + EM?
- **Idea:** Compare confidence, entropy, learned variance, cross-modal agreement and source-trained one-class detectors as predictors of per-sample, per-modality correctness under subject shift and EM corruption, then derive a rule for when to adapt.
- **Closest and difference:** mohapatra2026-sourcelearned argues that agreement fails on wearables (no EEG or EM). hu2026-gracd compares variance, entropy and confidence, but inside a distillation gate and for EM only.
- **Novelty:** Moderately novel (local, OpenAlex; no web search). The BSPC 2026 "reliability fusion" paper is unread.
- **Main risk:** The result may be "no signal works", with little to build on.

### C8. Role-switching co-teaching between EEG and EM
- **Idea:** Two EMA teachers, one per modality; the one judged more reliable for the current subject teaches the other, with fallback to one branch when EM is missing.
- **Closest and difference:** wang2026-ufama (confidence-screened cross-modal distillation, with source data); zhang2025-analytic (a leader modality updates the other, audio-video, no subject shift); simons2023-summit (source-free cross-modal pseudo-label fusion, vision).
- **Novelty:** Weak to moderate (local, OpenAlex, web). Mostly a recombination.
- **Main risk:** Depends on a valid reliability signal, which is C2's open question.

### C4. Eye-tracker failure benchmark for source-free adaptation
- **Idea:** One shared protocol of EM failures (blink bursts, track loss, calibration drift, whole-trial and whole-session loss) on the SEED family, with source-free and test-time baselines re-run under it.
- **Closest and difference:** MuteBench (arXiv 2605.15235) covers channel and segment loss on 9 clinical datasets; a WESAD sensor-failure benchmark exists (10.1016/j.sbsr.2026.101102); lee2026-testtime benchmarks TTA on EEG foundation models. None was found with EEG + EM and adaptation together.
- **Novelty:** Weak to moderate (local, OpenAlex; no web search).
- **Main risk:** The released EM features are already aggregated, so realistic failures are hard to simulate faithfully without raw gaze data.

### C5. Trial-structured online adaptation
- **Idea:** Adapt online on a stream where each trial carries one emotion, using trial-level evidence to denoise pseudo-labels and correct for batches with a single class.
- **Closest and difference:** SCROSS (zabihzadeh2026-scross) is state-aware, online and on SEED / SEED-IV, EEG only, and finds its self-supervised update adds little; li2023-ttime and niu2023-stable handle small or imbalanced batches outside emotion; shao2025-pfctta is online and EEG only.
- **Novelty:** Weak to moderate (local, OpenAlex, web).
- **Main risk:** "One trial, one emotion" is a property of the dataset design. Using it may count as leaking label structure, and SCROSS's negative result is a warning.

### C11. EM feature-group gating at test time
- **Idea:** Treat pupil, fixation, saccade and dispersion features as separate streams that can fail separately, and gate them during source-free adaptation.
- **Closest and difference:** hu2026-gracd has group-wise reliability for EM but no target adaptation and no corruption test; mohapatra2026-sourcelearned gates streams on wearables.
- **Novelty:** Moderately novel but narrow (local, OpenAlex; no web search).
- **Main risk:** Only 31 to 33 features. Better as a module inside C9 or C1.

### C7. Label-free model selection for EEG + EM adaptation
- **Idea:** Test which unsupervised validators choose good hyperparameters, or detect that adaptation is hurting, without target labels.
- **Closest and difference:** "Realistic Evaluation of TTA: Unsupervised Model Selection" (10.5220/0014320100004084) and SKADA-Bench (arXiv 2407.11676) do this outside EEG emotion recognition.
- **Novelty:** Weak: a known question moved to a new domain (local, OpenAlex, web).
- **Main risk:** With 12 to 20 subjects, differences between validators may not be significant. Needed as a control in any plan.

### C10. Backpropagation-free EEG + EM adaptation
- **Idea:** Closed-form adaptation that handles missing EM and reports time, memory and updated parameters.
- **Closest and difference:** li2026-backpropagationfree (EEG BCI, no EM); zhang2025-analytic (closed-form, audio-video corruption, no missing modality).
- **Novelty:** Weak (local, OpenAlex; no web search).
- **Main risk:** Models on DE features are already tiny, so the efficiency gain hardly matters.

### C6. Protocol audit of the 10 to 25 point gap
- **Idea:** A factorial re-run that attributes the gap to smoothing, session standardisation, target-based selection, transductive use of target data and clip overlap.
- **Closest and difference:** liu2026-libemer and shi2026-contextaware re-run strict protocols; Apicella et al. (arXiv 2210.01081) report that normalisation alone can beat domain adaptation in several cases, including about 81.5% cross-subject on SEED; latif2026-crosssubject is a protocol-normalised meta-analysis. Only the full factorial split is new.
- **Novelty:** Not novel enough alone (local, OpenAlex, web).
- **Main risk:** Seen as a repeat. Its controls, especially a **normalisation-only baseline**, belong in whichever idea is chosen.

## Controls every candidate needs

1. A normalisation-only baseline, in both causal and whole-session form.
2. No target labels for selection: hyperparameters fixed on held-out source subjects (G5).
3. Results on clips unseen in source training, next to standard LOSO (G7).
4. An EEG-only source-free baseline, to show that EM helps at all.

## Before the pick

- Please say which candidate to develop (C9, C1, C3 or another), or how to combine them.
- Please confirm the compute budget and whether you have the SEED-family EM features, SEED-IV and SEED-VII above all.
- Useful to have: the PDF of cui2026-shared (essential for C3, helpful for C9), and a working `S2_API_KEY`.
