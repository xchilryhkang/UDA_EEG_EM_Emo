# Checkpoint update: core re-tier (2026-12-17)

Answers to the human's Stage 1 checkpoint reply (Q1-Q7). The original `checkpoint.md` is kept unchanged. Source of truth for levels: `_work/core_levels.tsv`; full per-paper table: `_work/core_levels.md`; per-paper change list: `_work/tier_changes_2026-12-17_retier.tsv`.

## 1. Result

- Core: **69** papers (level A **24**, level B **45**); was 159. Related: 831 (frozen). 50 of 69 core papers have full text.
- 95 papers moved core -> related, 5 related -> core (EATA, SAR, G-SFDA, CoTTA, Mean Teacher), DEAP -> skip, imtiaz2024-enhanced -> related.
- Levels were assigned from the abstract. **4 level-A papers have no abstract** (nguyen2025-micga, bingtao2025-prodg, wang2025-contrastive, xiao2026-sourcefree); their level is provisional (from the title) until the PDF is read.
- PDFs now matched: CSMM (zhu2025-multimodal), MACDB (jimenezguarneros2025-multimodal2), CFDA-CSF, MMDA. I also downloaded 5 open arXiv PDFs for the new level-B papers (EATA, SAR, G-SFDA, CoTTA, Mean Teacher).

## 2. Boundary papers (decision, by abstract)

| id | level | decision and reason |
|---|---|---|
| ramazanova2025-test | A | TTA aimed at missing modalities (egocentric video). |
| guo2025-smoothing | A | TTA under simultaneous noise in several modalities (unreliable modalities). |
| li2026-bridging | B | General multimodal TTA; uses masked/complete modality combinations but missing modality is not the target. |
| wang2025-partitionthenadapt | B | Multimodal TTA on sample reliability and prediction bias; not modality missing or unreliable. |
| xie2025-platotta | B | Multimodal TTA for 3D segmentation; kept only as a teacher-student pseudo-label reference. |
| liu2025-multitosingle | A | Seed; single modality at test; abstract does not confirm EM among the five datasets. |
| jia2025-multimodal2 | A | BiM-TTA: TTA for missing multimodal data. Modalities (from full text): EEG/EOG/EMG (DEAP), EEG/ECG/GSR (MAHNOB-HCI); **no eye movement**. |
| xin2025-mocernet | related | Mismatched physiological modalities; abstract names neither EEG+EM nor SFDA/TTA. |
| nguyen2025-micga | A (provisional) | Seed on incomplete modalities; no abstract. |
| hu2026-gracd | A | EEG+EM, models EM feature-group reliability; EM-only at inference. |
| shi2026-contextaware | A | EEG+EM, robust to missing/noisy eye data on SEED and SEED-IV. Not DA. |
| wang2026-ufama | A | EEG+EM cross-subject DA with per-modality reliability screening. Setting is **UDA with source data**, not SFDA. |
| liu2024-contrastive | related | Missing-modality imagination on audio/video/text. |
| dobler2023-robust | B | General TTA, mean teacher (RMT), includes a source-free setting. |
| chen2026-beyond | B | Stimulus-dependence evaluation (FACED); one of the 8 protocol papers. |
| shu2026-testtime | B | Test-time denoising of multimodal noise on multi-omics; method reference only. |
| lin2026-missmacbench | related | Missing-modality benchmark on audio/video/text. |

## 3. Moved down to related (95), by reason

- **25**: Q1: EEG-only method using source data (not SFDA/TTA)
  zhong2020-eegbased, zheng2017-identifying, liu2022-comparing, li2018-bihemisphere, chen2021-msmda, li2022-dynamic, zhou2023-prpl, song2021-variational, wang2024-dmmr, ye2024-semisupervised, zhou2024-eegmatch, nath2020-comparative, jimenezguarneros2023-crosssubject, li2023-msfran, chen2022-multimodal, tang2025-udadda, bethge2022-exploiting, cui2025-physiosync, tao2023-local, liu2024-vbhgnn, huang2025-novel, anubhav2024-across, ye2025-tpcamda, wang2026-hedn, wang2025-dualmaxup
- **13**: Q1: distillation from/to video, face or non-EM modalities (EEG+GSR/physiological), not EEG+EM
  zhang2022-visualtoeeg, liu2023-emotionkd, aslam2023-privileged, zhang2024-llmenhanced, jia2025-crossmodal, wu2025-crossmodal, aslam2024-multi, hou2026-biokd, sepahvand2026-distilling, xu2026-uncertaintyaware, liu2026-crossmodal, jang2026-crossmodal, li2025-neurogazedistill
- **9**: Q1: EEG+EM fusion without DA or missing-modality handling
  guo2019-multimodal, zhao2019-classification, fu2023-novel, wang2021-emotion, fu2024-crossmodal, jin2023-graph, chen2025-deeply, li2026-msfl, wang2025-emotion2
- **8**: Q1: other medical-segmentation SFDA (only DPL, CBMT, UP2D kept)
  wu2023-uplsfda, li2023-enhancing, huai2023-contextaware, zhao2024-stable, liu2023-decoupled, liu2025-srplsfda, li2022-adaptive, zhang2025-iplc
- **8**: Q1 cap: EEG+EM DA/KD using source data (or labelled target), lower priority than the 8 kept in B; flagged to human
  jimenezguarneros2025-multimodal, liu2023-transformerbased, sarikaya2024-modality, liu2023-multitask, jimenezguarneros2026-jdarsdb, liu2026-unified, song2026-prototypeconstrained, hong2026-domain
- **7**: Q1: missing modality on audio/video/text
  zhao2021-missing, wang2023-incomplete, guo2024-multimodal, liu2024-contrastive, zuo2023-exploiting, zhong2025-robust, lin2026-missmacbench
- **5**: Q1: protocol/leakage paper beyond the cap of 8 (latif2026 has no abstract)
  li2022-benchmarking, pandilova2026-participant, latif2026-crosssubject, sugata2026-eegbased2, suo2026-checkpoint
- **4**: Q1: general SFDA/TTA pseudo-label paper trimmed to meet the 70 cap (kept in B: SHOT, NRC, AaD, AdaContrast, Litrico 2023, C-SFDA)
  goyal2022-test, jonghyun2022-confidence, zhang2022-divide, chu2022-denoised
- **4**: Q1: EEG+EM with EM-only inference but no DA and no EM-unreliable handling (borderline: EEG-missing family; CMCRD and GRACD kept as A)
  yan2021-simplifying, jiang2024-functional, wang2024-eeg, fu2025-threestage
- **3**: Q1: cultural-difference study
  liu2022-identifying, gong2023-crosscultural, aung2026-crosscultural
- **2**: Q1: EEG TTA outside emotion recognition (kept T-TIME and SPDIM as B)
  wimpff2024-calibrationfree, lee2026-testtime
- **2**: Q1/Q4: other dataset (not SEED family)
  li2026-feelafnirseeg, morampudi2026-evaluationprotocol
- **2**: Q1: Zenodo archive record
  peng2026-reproducibility, zhengyuan2026-reproducibility
- **1**: Q3: cross-dataset EEG DA that uses source data (UDA, not source-free)
  imtiaz2024-enhanced
- **1**: Q1: EEG+EM subject-dependent/cross-subject comparison; title only, no DA or missing-modality evidence
  zhu2024-eegeye
- **1**: Q1 boundary: mismatched-modality physiological signals; abstract names neither EEG+EM nor SFDA/TTA
  xin2025-mocernet

## 4. Things I need you to check

1. **EEG-to-EM single-modality family demoted.** yan2021-simplifying, wang2024-eeg, fu2025-threestage and jiang2024-functional (EEG at training, EM-only at inference, no DA, no EM-unreliability handling) went to related. CMCRD and GRACD stay in A. Say if you want them back.
2. **EEG+EM DA with source data: 8 kept in B (plus MAET), 8 demoted** to fit the cap (jimenezguarneros2025-multimodal, jimenezguarneros2026-jdarsdb, liu2026-unified, hong2026-domain, song2026-prototypeconstrained, liu2023-multitask, liu2023-transformerbased, sarikaya2024-modality). Your criteria would put them in B.
3. **Level-A mix.** 6 EEG-emotion SFDA/TTA (Imtiaz x2, ProDG, wang2025-contrastive, xiao2026, PFC-TTA); 10 generic or physiological multimodal TTA with missing or unreliable modality; 8 EEG+EM or cross-modal with missing-modality or reliability handling. **No A paper combines SFDA/TTA with EEG+EM**, which is the open spot in this set.
4. **Dates and fit.** zheng2015-investigating (SEED) is outside 2019+ but kept as the dataset paper. li2025-spdim and li2023-ttime are EEG TTA/SFDA but not emotion (B).
5. **Protocol papers** limited to 8: libeer, libemer, kukhilava2025, lei2025-impact2, xu2026-how, chen2026-beyond, gerster2026-stimulus, sorodoc2026. Dropped: pandilova2026, suo2026, sugata2026, latif2026 (no abstract), li2022-benchmarking.

## 5. Targeted query: modality dropout / augmentation simulating missing modality (EEG, EM)

3 OpenAlex title+abstract queries (2019-2026): 145 unique hits (200 / 64 / 47 raw). Results in `_work/modality_dropout_hits.json`. **No paper added to core**: none meets A/B. Nearest hits, left where they are:
- luo2026-subjectinvariant (TAFFC 2026, EEG+EM, masked cross-modal alignment on SEED series): mask is a channel perturbation for subject invariance, not a missing modality; already in related.
- an2026-cosim (EM-only emotion recognition with similarity-guided augmentation): no abstract, EEG missing; stays skip.
- mohapatra2026-sourcelearned (modality-dropout curriculum + TTA): already core A.
- Others (WESAD missing-modality benchmark, Modmix for pain, MD-RAD for IoMT) are not EEG/EM emotion; not added.

## 6. Core papers without full text: please download (level A first)

Save each as `literature/pdfs/<id>.pdf`.

### Level A without full text (9 of 24)

| id | title | year | venue | status | link |
|---|---|---:|---|---|---|
| hu2026-gracd | GRACD: Group-wise reliability-aware cross-modal distillation for eye-movement emotion | 2026 | Journal of King Saud Universit | abstract-only | https://doi.org/10.1007/s44443-026-01477-w |
| li2026-joint | Joint learning across multi-source datasets for multi-modal emotion recognition under | 2026 | Journal of Computational Desig | abstract-only | https://doi.org/10.1093/jcde/qwag005 |
| xiao2026-sourcefree | Source-Free Domain Adaptation for EEG Emotion Recognition via Multi-Granularity Contr | 2026 | Lecture notes in computer scie | title-only | https://doi.org/10.1007/978-981-92-3432-5_5 |
| bingtao2025-prodg | ProDG: A proxy-domain-guiding strategy for multi-source-free domain adaptation in EEG | 2025 | Knowledge-Based Systems | title-only | https://doi.org/10.1016/j.knosys.2025.114318 |
| lei2025-twolevel | Two-Level Test-Time Adaptation in Multimodal Learning | 2025 | International Joint Conference | abstract-only | https://doi.org/10.1109/ijcnn64981.2025.11228216 |
| liu2025-multitosingle | Multi-to-Single: Reducing Multimodal Dependency in Emotion Recognition Through Contra | 2025 | Proceedings of the AAAI Confer | abstract-only | https://doi.org/10.1609/aaai.v39i2.32134 |
| nguyen2025-micga | Mi-CGA: Cross-modal Graph Attention Network for robust emotion recognition in the pre | 2025 | Neurocomputing | title-only | https://doi.org/10.1016/j.neucom.2025.129342 |
| shao2025-pfctta | PFC-TTA: Parameter-Free Classifier for Test Time Adaptation in Emotion Recognition | 2025 | International Joint Conference | abstract-only | https://doi.org/10.1109/ijcnn64981.2025.11227210 |
| wang2025-contrastive | A contrastive self-supervised learning method for source-free EEG emotion recognition | 2025 | User Modeling and User-Adapted | title-only | https://doi.org/10.1007/s11257-024-09424-y |

### Level B without full text (10 of 45)

| id | title | year | venue | status | link |
|---|---|---:|---|---|---|
| gerster2026-stimulus | Stimulus identity rather than emotion drives EEG classification on the FACED dataset | 2026 | preprint | abstract-only | https://doi.org/10.64898/2026.06.12.731889 |
| sorodoc2026-quantifying | Quantifying Data Leakage in EEG Emotion Classification: A Four-Tier Evaluation Framew | 2026 | International Conference on Sy | abstract-only | https://doi.org/10.1109/icstcc70941.2026.11801623 |
| xie2025-platotta | PLATO-TTA: Prototype-Guided Pseudo-Labeling and Adaptive Tuning for Multi-Modal Test- | 2025 | ACM International Conference o | abstract-only | https://doi.org/10.1145/3746027.3755793 |
| chen2024-comprehensive | Comprehensive Multisource Learning Network for Cross-Subject Multimodal Emotion Recog | 2024 | IEEE Transactions on Emerging  | abstract-only | https://doi.org/10.1109/tetci.2024.3406422 |
| gong2024-ciabl | CiABL: Completeness-Induced Adaptative Broad Learning for Cross-Subject Emotion Recog | 2024 | IEEE Transactions on Affective | abstract-only | https://doi.org/10.1109/taffc.2024.3392791 |
| jiang2024-seedvii | SEED-VII: A Multimodal Dataset of Six Basic Emotions With Continuous Labels for Emoti | 2024 | IEEE Transactions on Affective | abstract-only | https://doi.org/10.1109/taffc.2024.3485057 |
| jiang2023-multimodal | Multimodal Adaptive Emotion Transformer with Flexible Modality Inputs on A Novel Data | 2023 | ACM International Conference o | abstract-only | https://doi.org/10.1145/3581783.3613797 |
| li2019-classification | Classification of Five Emotions from EEG and Eye Movement Signals: Discrimination Abi | 2019 | International IEEE/EMBS Confer | abstract-only | https://doi.org/10.1109/ner.2019.8716943 |
| zheng2018-emotionmeter | EmotionMeter: A Multimodal Framework for Recognizing Human Emotions | 2018 | IEEE Transactions on Cyberneti | abstract-only | https://doi.org/10.1109/tcyb.2018.2797176 |
| zheng2015-investigating | Investigating Critical Frequency Bands and Channels for EEG-Based Emotion Recognition | 2015 | IEEE Transactions on Autonomou | abstract-only | https://doi.org/10.1109/tamd.2015.2431497 |

