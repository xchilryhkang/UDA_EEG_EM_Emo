# Literature review: source-free cross-subject adaptation for EEG + eye-movement emotion recognition with unreliable or missing eye movements

Lit-reviewer, Stage 3. 2026-12-18. Companion file for the former: `gaps.json`.

## 1. Search summary

- Sources: OpenAlex (main), OpenReview (ICLR / NeurIPS / ICML 2024-25), Crossref (MICCAI), arXiv, human-supplied PDFs. DBLP was blocked by an anti-bot page and was not bypassed; Semantic Scholar was not used (human decision, Q6). Details: `_work/search_log.md`, counts per step / venue / year: `_work/coverage.md`.
- Pool: 37,243 merged candidate records; 5,047 screened into `papers.jsonl` (29,860 more had no topic overlap and are listed in `_work/screened_out.jsonl`).
- Recall on the 8 seed papers: 8/8 (SHOT was found only by the ICML venue sweep and title lookup, not by keywords).
- After the human's re-tiering (Stage 1 answers Q1-Q7): **core 68** (level A 23, level B 45), related 832, skip 4,147. DEAP-centred and MAHNOB papers were moved out of core; the related tier is frozen.
- Read basis of the 68 core notes (`notes/<id>.md`): 58 full text, 10 abstract only.
- Venue coverage caveat: CVPR, ICCV, AAAI, IJCAI, ACM MM, ICASSP, EMBC and BIBM rely on OpenAlex only.

## 2. Taxonomy

Classified by what is available at adaptation time and what happens to eye movements (EM). "S" = labelled source data, "T" = unlabelled target data.

| Family | S at adaptation | T at adaptation | EM in target | Core papers |
|---|---|---|---|---|
| **A. Cross-subject UDA, EEG + EM** | yes | yes (offline) | complete | zhu2025-multimodal (CSMM), jimenezguarneros2024-cfdacsf, jimenezguarneros2024-mmda, wu2026-ideal, tang2026-hadua, wang2026-ufama (per-sample modality quality), gong2024-ciabl |
| **A'. UDA, EEG + EM, EM missing in target** | yes | yes | missing (0-100%) | wu2026-aligning (GUARD), the only one |
| **B. Supervised / DG cross-subject, EEG + EM, no target adaptation** | training only | no | complete, missing or noisy | shi2026-contextaware (CTD-GNet; EM missing 20-100%, EM noise), li2026-joint (DGCDLNet; EEG missing), hu2026-gracd (EM-only inference), kan2026-cmcrd (privileged modality), chen2024-comprehensive (CMSLNet), jiang2024-seedvii / jiang2023-multimodal (MAET, flexible inputs) |
| **B'. Few labelled target samples, EEG + EM** | yes | labelled recalibration set | complete | jimenezguarneros2025-multimodal2 (MACDB) |
| **C. Subject-dependent missing-modality, EEG + EM** | n/a | n/a | missing | liu2025-multitosingle (M2S) |
| **D. SFDA / TTA for EEG emotion (EEG only)** | no | yes | n/a (no EM) | imtiaz2026-practical, imtiaz2026-enhanced (+TTT), bingtao2025-prodg (multi-source-free), wang2025-contrastive, xiao2026-sourcefree, shao2025-pfctta (online) |
| **D'. SFDA / TTA for EEG (other tasks)** | no | yes | n/a | li2025-spdim (label shift), li2023-ttime (online MI) |
| **E. Multimodal TTA, unreliable modality (no physiology except E3)** | no | yes (online) | corrupted / missing | E1 audio-video: yang2024-testtime (READ), guo2025-smoothing (SuMi), lei2025-twolevel, zhang2025-analytic, wang2025-partitionthenadapt (PTA), li2026-bridging (BriMPR), li2026-calibrating (AdaPGC), ramazanova2025-test (MiDl). E2 language / vision-language / other: chen2026-testtime (TLP), aslam2026-ttsdfar, guo2025-bridging (CASP), shu2026-testtime, xie2025-platotta. E3 physiology: jia2025-multimodal2 (BiM-TTA; DEAP / MAHNOB, trial-wise CV, no cross-subject shift), mohapatra2026-sourcelearned (CARAT; wearables) |
| **F. General SFDA / TTA baselines** | no | yes | n/a | liang2020-really (SHOT), yang2021-exploiting (NRC), yang2022-attracting (AaD), chen2022-contrastive (AdaContrast), yang2021-generalized (G-SFDA), wang2021-tent, niu2022-efficient (EATA), niu2023-stable (SAR), wang2022-continual (CoTTA), dobler2023-robust (RMT) |
| **G. Teacher-student pseudo-label denoising** | no | yes | n/a | tarvainen2017-mean, chen2021-sourcefree (DPL), tang2023-sourcefree2 (CBMT), nguyen2026-up2d, litrico2023-guiding, karim2023-csfda |
| **H. Datasets and evaluation protocol** | - | - | - | zheng2015-investigating (SEED), zheng2018-emotionmeter (SEED-IV), li2019-classification (SEED-V), jiang2024-seedvii; liu2025-libeer, liu2026-libemer, kukhilava2025-evaluation, lei2025-impact2, sorodoc2026-quantifying, xu2026-how, chen2026-beyond, gerster2026-stimulus |

**Empty cell:** source-free (no S at adaptation) AND EEG + EM AND missing or unreliable EM in the target. Families A' and B handle missing EM but use source data or no adaptation; family D is source-free but EEG only; family E is source-free with unreliable modalities, but on audio, video, text or wearables, and E3 has no cross-subject shift (BiM-TTA) or no EEG / EM (CARAT).

## 3. Results on the SEED family, with protocols

Numbers are copied from the papers' own tables or text as recorded in the notes; nothing is re-computed. Rows are **not directly comparable**: protocol, sessions and model selection differ, as the last columns show. "Test sel." = the note found model or hyperparameter selection on target / test labels, or no stated selection rule.

### 3.1 EEG + EM, complete EM, cross-subject (accuracy %)

| Paper | Setting | Protocol | SEED | SEED-IV | SEED-V | Test sel. | Source |
|---|---|---|---:|---:|---:|---|---|
| wu2026-ideal | UDA | LOSO intra-session | 95.69 | 94.27 | 94.75 | not stated | Table I |
| wu2026-ideal | UDA | LOSO all-session | 94.31 | 86.79 | 88.13 | not stated | Table II |
| wu2026-aligning (GUARD) | UDA | LOSO | 94.99 | 92.26 | 95.30 | not stated | Table 1 |
| zhu2025-multimodal (CSMM) | UDA | LOSO | 94.96 | 89.82 | 89.22 | yes (grid search over epochs, no validation set) | Table II |
| tang2026-hadua | UDA | LOSO | 94.68 | 92.00 | - | unspecified validation set | Table II |
| wang2026-ufama | UDA | LOSO | 94.53 | 92.73 | - | not stated | Tables 3, 6 |
| jimenezguarneros2024-cfdacsf | UDA | LOSO per session (3 sessions) | 93.05 / 85.87 / 91.20 | 85.72 / 89.60 / 86.88 | 88.49 / 91.37 / 91.57 | best runs also reported | Abstract, Table VII |
| jimenezguarneros2025-multimodal2 (MACDB) | supervised DA (labelled recalibration) | LOSO, test ~ recalibration distribution | 86.68 | 85.03 | 86.48 | - | Conclusion |
| jimenezguarneros2025-multimodal2 (MACDB) | same method | LOSO, assumption dropped | 69.44 | 71.00 | 71.90 | - | Conclusion |
| chen2024-comprehensive (CMSLNet) | DG | not in abstract | - | 83.15 | 87.32 | unknown | Abstract |
| shi2026-contextaware (CTD-GNet) | supervised, no adaptation | strict LOSO, 4-s windows, no smoothing, 17 baselines re-run | 84.91 | 76.17 | - | session-wise standardisation uses test-session statistics | Table 1 |
| kan2026-cmcrd | supervised, decision fusion (BiHDM) | LOSO | 85.72 | 68.59 | 68.66 | not stated | Table 5 |
| liu2026-libemer (CFDA-CSF re-run) | UDA, re-implemented | LibEMER subject-independent | - | - | 74.74 (reported 80.01) | strict validation | Table 3 |

The UDA rows (91-96%) and the strict / supervised rows (69-86%) differ by roughly 10-25 points on SEED-IV and SEED-V. The papers do not let one separate method gains from protocol effects (target data in training, smoothing, model selection, stimulus overlap); see Section 5.

### 3.2 EEG + EM with missing or unreliable EM in the target (accuracy %)

| Paper | Setting | Condition | SEED | SEED-IV | SEED-V | Source |
|---|---|---|---:|---:|---:|---|
| wu2026-aligning (GUARD) | UDA | EM fully missing (EEG-only target) | 91.06 | 77.33 | - | Table 1 |
| wu2026-aligning (GUARD) | UDA | session 2, EM missing | 89.84 | - | 77.7 | Table 2 |
| shi2026-contextaware (CTD-GNet) | supervised | EM missing 20 / 60 / 100% | 84.2 / 79.3 / 66.1 | 74.5 / 65.1 / 43.8 | - | Table 7 |
| shi2026-contextaware (Bimodal-LSTM re-run) | supervised | EM missing 20 / 60 / 100% | 83.6 / 80.3 / 61.0 | 74.3 / 63.2 / 37.2 | - | Table 7 |
| shi2026-contextaware (CTD-GNet) | supervised | EM Gaussian noise, 1 std | 80.5 | 66.5 | - | Table 7 |
| kan2026-cmcrd | privileged EM, EEG-only student (BiHDM) | EM absent at test | 85.81 | 69.92 | 61.87 | Table 2 |
| kan2026-cmcrd | EEG-only BiHDM | EEG only throughout | 81.51 | 68.33 | 57.14 | Table 2 |

For the reverse case (EEG missing, EM only) see li2026-joint (74.33 / 70.21 / 75.77) and hu2026-gracd (73.54 SEED-IV, 72.48 SEED-V).

### 3.3 Source-free / test-time adaptation, EEG only (accuracy %)

| Paper | Setting | Protocol | Result | Test sel. | Source |
|---|---|---|---|---|---|
| bingtao2025-prodg | multi-source-free DA | LOSO, offline target | SEED 85.9, SEED-IV 70.4 (source ensemble 68.1 / 50.1; SHOT 76.6 / 60.3) | hyperparameters reported on target subjects | Tables 3-5 |
| wang2025-contrastive | SFDA | LOSO, 10-s smoothing | SEED 88.3 (table) vs 89.2 (abstract) | not stated | Table 4 |
| shao2025-pfctta | online TTA | LOSO | SEED-IV 51.47 (EEGNet 37.10) | yes ("best performance on the target domain were saved") | Tables II-III |
| imtiaz2026-practical | SF-UDA | cross-dataset | DEAP to SEED binary 65.84 (no adaptation 54.24) | yes (k and pseudo-label choices by target accuracy) | Tables 1, 5 |
| imtiaz2026-enhanced | SF-UDA + TTT | cross-dataset | DEAP to SEED binary 69.56 | as above | Table 1 |
| xiao2026-sourcefree | SFDA | cross-dataset | average SEED/DEAP 68.9 (ProDG 63.9, SPDIM 62.2) | see note | Table 1 |

No paper in this table uses eye movements.

### 3.4 Multimodal TTA under missing modality (non-EEG), to show failure modes

| Paper | Data | Finding | Source |
|---|---|---|---|
| ramazanova2025-test (MiDl) | Epic-Kitchens, 75% missing | Tent 24.2 and ETA 20.6 vs no adaptation 37.9; MiDl 46.4 | Table 1 |
| aslam2026-ttsdfar | MELD, Video-LLaVA | TENT about 0.17 F1, EATA about 0.25-0.29 vs no adaptation 0.59 | Table 1 |
| guo2025-smoothing (SuMi) | Kinetics50-C strong OOD + missing | entropy baselines collapse to about 1 on the Mix column; SuMi 18.4 vs source 16.9 | Table 2 |
| li2026-calibrating (AdaPGC) | Kinetics50 missing | READ, TSA, BriMPR fall below the source model (64.9); AdaPGC 66.2 | Table IV |
| chen2026-testtime (TLP) | MM-IMDb, 70% missing | TENT 13.87 vs non-adapted 44.76 | Table 1 |
| mohapatra2026-sourcelearned (CARAT) | wearable IMU + physiology | on heterogeneous sensors, TENT and EATA beat multimodal PTA in all six settings | Text, Table 1 |

## 4. Trends

1. **EEG + EM cross-subject UDA has saturated reported accuracy on SEED** (94-96% for CSMM, IDEAL, GUARD, HADUA, UF-AMA) while independent re-runs give lower numbers (LibEMER re-runs CFDA-CSF on SEED-V at 74.74 vs 80.01 reported; Bimodal-LSTM 84.21 vs 93.97 subject-dependent on SEED).
2. **Missing EM is moving into EEG + EM work since 2025**, but through UDA (GUARD), supervised robustness (CTD-GNet) or privileged learning (CMCRD, GRACD, M2S, DGCDLNet), not through source-free adaptation.
3. **EEG SFDA is mostly EEG only and largely cross-dataset** (Imtiaz, xiao2026, SPDIM). The cross-subject LOSO ones are ProDG, wang2025-contrastive and PFC-TTA.
4. **Multimodal TTA moved from "corrupted modality" (READ, 2024) to "missing modality" (MiDl, SuMi, AdaPGC, TLP, TTSD-FAR, 2025-26)**. A common design decision is to use only the complete samples, or the dominant modality, as the anchor during adaptation (MiDl, TLP, AdaPGC, TTSD-FAR).
5. **Entropy minimisation is a weak baseline under missing modalities.** Tent, EATA and ETA collapse below the no-adaptation model in several papers (Section 3.4), but CARAT finds the opposite ranking on heterogeneous wearable sensors.
6. **Pseudo-label denoising with a teacher** (mean teacher, CoTTA, RMT, CBMT, UP2D) is the standard way to stabilise source-free self-training outside EEG; the EEG emotion SFDA papers read filter or weight pseudo-labels by confidence, centroid agreement or neighbours (imtiaz2026-practical, imtiaz2026-enhanced, wang2025-contrastive, xiao2026-sourcefree, shao2025-pfctta) or correct them (bingtao2025-prodg), but none uses an EMA teacher-student scheme (MMDA keeps an EMA of weights, but it is UDA with source data).
7. **Evaluation-protocol papers are growing fast in 2025-26** (LibEER, LibEMER, Kukhilava, Lei, Sorodoc, Xu, Chen, Gerster). They agree that reported EEG emotion accuracy is inflated by leakage, missing validation sets and stimulus-identity shortcuts.

## 5. Open problems

The machine-readable list, with types and supporting papers, is in `gaps.json`. In short:

1. **Untested combination.** No paper adapts an EEG + EM model to a new subject without source data when EM is missing or unreliable in that subject (G1).
2. **Shared assumption: complete samples exist in the target.** MiDl, TLP, AdaPGC and TTSD-FAR rely on complete-modality samples or the dominant modality as an anchor; for a subject whose eye tracker fails for the whole session, no such samples exist. GUARD assumes source data at adaptation (G2).
3. **Shared assumption: cross-modal agreement indicates reliability.** Several multimodal TTA methods use it; CARAT argues it fails for heterogeneous sensors, and EEG and EM are heterogeneous. Under LOSO, GRACD finds EM transfers better than EEG, the opposite of the subject-dependent order, so which modality is the "reliable" one is not fixed (G3).
4. **Conflicting results: entropy-based TTA under missing modality** (collapse in audio-video and vision-language papers; competitive on heterogeneous wearables). Untested on EEG + EM (G4).
5. **Evaluation flaws:** test-set or target-label model selection (PFC-TTA, Imtiaz, CSMM, ProDG); transductive standardisation with test-session statistics (CTD-GNet, GRACD); 13-17 point swings from the recalibration-distribution assumption alone (MACDB); stimulus-identity shortcuts in LOSO (Xu, Chen, Gerster; EEG only so far); baselines copied from other papers (G5-G8).
6. **Online, small-batch, label-imbalanced streams.** One subject's trials arrive in temporally correlated blocks of a single emotion. SAR shows TTA becomes unstable under small batches and online label shift; T-TIME shows BN adaptation hurts on small EEG batches. EEG + EM papers evaluate offline (G9).
7. **Efficiency.** Multi-source-free methods keep one model per source subject (ProDG: 14-31 models); multimodal TTA with LVLMs needs extra forward passes. Not measured for wearable EEG + EM (G10).

## 6. Not read in full

- **Core, abstract only (10):** zheng2015-investigating, zheng2018-emotionmeter, li2019-classification, jiang2024-seedvii, jiang2023-multimodal, gong2024-ciabl, chen2024-comprehensive, xie2025-platotta, gerster2026-stimulus, sorodoc2026-quantifying. Their notes use only the abstract.
- **Core, full text but numbers not re-recorded:** the 11 general SFDA / TTA baselines in family F and Mean Teacher (setting and mechanism only), and some cells of garbled PDF tables (CTD-GNet Table 1 baselines, CMCRD Table 2, UF-AMA Table 7, GRACD Table 3, MMDA Table 2, LibEMER Table 4, C-SFDA ablation); each note says which values were skipped.
- **Related tier (832):** not noted, by the human's decision to freeze it; 43 of them have PDFs in `pdfs/`.
- **Unresolved inconsistencies inside papers:** wang2025-contrastive (abstract 89.2 vs table 88.3), bingtao2025-prodg (DEAP 65.3 vs 65.1; source 68.1 vs 70.4), shao2025-pfctta (near-identical per-subject values across SEED-IV and DEAP), liu2026-libemer (56.89 SEED-IV figure cited by shi2026-contextaware not verified in the garbled table).
- **Possible duplicate:** jiang2023-multimodal (ACM MM) and jiang2024-seedvii (TAFFC) present the same MAET model and dataset.
