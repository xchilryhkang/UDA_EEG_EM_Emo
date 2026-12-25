# Checkpoint: Stage 1 (search and screen) of the SFDA EEG+EM emotion literature review

Date: 2026-12-17. Role: lit-reviewer. Nothing outside `literature/` was written. Please read sections 1, 5 and 6 first; sections 2 and 3 are the lists you asked for.

## 1. Totals and recall

Pool: 37,243 merged candidate records from OpenAlex, OpenReview, Crossref (MICCAI), arXiv. `papers.jsonl` holds the 5,047 records that had some topic overlap; 29,860 more had none and are only in `_work/screened_out.jsonl`.

| Tier | Papers | access: full | abstract-only | none |
|---|---:|---:|---:|---:|
| core | 159 | 83 | 68 | 8 |
| related | 742 | 0 | 721 | 21 |
| skip (with reason) | 4,146 | 0 | 3,932 | 214 |

- Core was chosen by me by reading the top-ranked titles/abstracts of 9 sub-area buckets, not by a score threshold; related is capped per rule (quotas in `_work/tier_changes.md`); skip includes "below related cut" entries the human can promote.
- Tiered by title only (no abstract obtainable): 8 core, 21 related, 214 skip. Core: zhu2024-eegeye, nguyen2025-micga, jimenezguarneros2025-multimodal2, bingtao2025-prodg (ProDG), wang2025-contrastive, jimenezguarneros2026-jdarsdb, latif2026-crosssubject, xiao2026-sourcefree.
- 26 of 159 core are preprints (not peer reviewed as found), mostly 2026 arXiv. 81 core are 2025-2026.

**Recall on the 8 seeds: 8/8 = 100%.** Misses and fixes along the way:
- SHOT: missed by all keyword queries (abstract says "source data ... hypothesis transfer", never "source-free"); found by the ICML venue sweep and by title lookup. No search fix needed beyond that, but it shows the keyword step alone gives 7/8.
- GUARD: "GUARD" is not in the paper title. It is the method in "Aligning the Incomplete: Joint Distribution Calibration for Multimodal EEG-Eye Emotion Recognition" (arXiv 2609.39413); acronym confirmed in the PDF. Found by keyword steps under its real title.
- "Imtiaz & Khan (?)" matched three papers, all kept: imtiaz2026-practical (TAFFC 2026, arXiv 2504.03707, source-free), imtiaz2026-enhanced (arXiv 2606.28202, source-free + predictive coding + TTT), imtiaz2024-enhanced (CBM 2024, UDA not source-free).

## 2. Core papers (159)

Full list, newest first, in the table at the end of this file (section 7).

## 3. Core papers without full text (76), please download into `pdfs/` as `<id>.pdf`

Links are DOI/landing pages. I found no open version (OpenAlex OA locations, arXiv title search). Full table in section 8. The ones I most need for Stage 2: **bingtao2025-prodg (ProDG, KBS)**, **jimenezguarneros2024-cfdacsf**, **jimenezguarneros2024-mmda**, **nguyen2025-micga**, **liu2025-multitosingle (AAAI 2025)**, **jiang2024-seedvii**, **wang2024-dmmr**, **xiao2026-sourcefree**, zheng2015-investigating (SEED), zheng2018-emotionmeter (SEED-IV) and liu2022-comparing (SEED-V).

## 4. Proposed key groups (top 10; details in `_work/key_groups.md`)

1. BCMI Lab, SJTU (Bao-Liang Lu, Wei-Long Zheng, Wei-Bang Jiang, Wei Liu): authors of SEED, SEED-IV, SEED-V, SEED-VII; 19 core papers.
2. SCUT (Yang Wu, Jinpeng Li): IDEAL and GUARD (2026). MS-MDA's Jinpeng Li is listed at Ningbo, not SCUT, in OpenAlex: please check.
3. UNAM (Magdiel Jimenez-Guarneros, Gibran Fuentes-Pineda): 6 core multimodal/multi-source cross-subject DA papers.
4. HUST (Dongrui Wu, Siyuan Kan): CMCRD (TAFFC 2026), T-TIME, SFDA seizure classification.
5. TMU (Md Niaz Imtiaz, Naimul Khan): source-free EEG emotion recognition (3 papers).
6. CASIA/Ningbo (Huiguang He, Ming Jin, Hao Chen): MS-MDA, PGCN, Graph-to-Grid; namesake risk.
7. Sichuan U (Xi Peng, Mouxing Yang): READ (ICLR 2024).
8. UAB/CVC (Shiqi Yang, Joost van de Weijer): NRC, AaD, G-SFDA.
9. UC Berkeley (Dequan Wang, Trevor Darrell): TENT.
10. SCUT/Macau (C. L. Philip Chen, Tong Zhang, Xinrong Gong): CiABL, cross-cultural EEG-EM, BiDANN; namesake risk.
Also listed: medical pseudo-label SFDA line (DPL, CPR, CBMT, UP2D authors), and ProDG's authors (one paper).

## 5. Limits hit and uncertainties

- **Semantic Scholar: S2_API_KEY rejected (HTTP 403)**, anonymous access rate-limited. Not used. Please check the key.
- **DBLP blocked** (anti-bot "Making sure you're not a bot" page after ~40 requests). Not bypassed. Conference coverage for CVPR, ICCV, AAAI, IJCAI, ACM MM, ICASSP, EMBC and BIBM therefore rests on OpenAlex only (plus OpenReview for ICLR/NeurIPS/ICML 2024-25, Crossref for MICCAI). A CVF Open Access / PMLR / IJCAI pass was not done.
- OpenAlex: no `*` wildcards; cursor paging capped at 3,000 per query; 7,673 of the 37,243 pool records had no abstract (tiered by title if they matched anything).
- Abstracts could not be obtained for ProDG and 28 other non-skip papers (8 core, 21 related in total, counting ProDG).
- **Not found in any index searched: BiM-TTA, AMFDA, MACDB** (named in CLAUDE.md), and the baselines MSBLS, RHPRNet, MWACN, MHESA. I could not tell whether these are unpublished, differently named, or not indexed.
- The tiering of ~4,100 stored skips and 29,860 screened-out records was done by regex rules, not by eye; only the top of each bucket was reviewed. Expect some relevant papers among rule-skipped ones, especially unusual wording.
- Step 10 (baselines) was only done for IDEAL, GUARD, CMCRD and the two Imtiaz & Khan papers; other core papers lack full text or were not mined.
- Snowball round 1 added 1.4% new relevant papers (stop rule < 5%), but it ran on the first-pass core list; if you change the core list, rerun.
- Key-group ranking is name-based and OpenAlex merges namesakes; survey presence was not measured.
- Several core papers are 2026 preprints I have only seen as abstracts or PDFs, with no peer review; treat their numbers with care in Stage 2.
- Python is not installed; all tooling is Node scripts in `_work/scripts/`. I did not install any package. `logs/decisions.md` belongs to the lead role, so my decisions are in `_work/search_log.md` (section "Decisions").
- CLAUDE.md's "Parten Recognition" was read as Pattern Recognition.

## 6. Questions for the human

1. Core has 159 papers; a full read of all is large. Do you want me to cut core to roughly 80-100 (e.g., drop general missing-modality papers on audio-visual-text, and older EEG+EM fusion papers), or keep 159?
2. Unresolved names: what are the exact titles or links for BiM-TTA, AMFDA, MACDB? Is "CSMM" the TAFFC 2025 paper `zhu2025-multimodal`?
3. Which of the three Imtiaz & Khan papers did you mean in the seed list? All are kept as core.
4. Datasets: the benchmark list is SEED, SEED-IV, SEED-V, SEED-VII. Do you want other EEG+eye-tracking emotion datasets screened as well (e.g., MAHNOB-HCI)? Only SEED-family and DEAP are currently tracked.
5. Please fix the Semantic Scholar key, or tell me to proceed without S2. Can you retry DBLP access from your network, or should I treat venue coverage as complete enough?
6. Please download the 76 core PDFs in section 8 (priority list in section 3). Reply when done; I will then match them and start Stage 2.
7. OK to keep the "related" cap (742)? Any sub-area you want widened (the evaluation-protocol/leakage area has many 2026 preprints; augmentation/modality dropout for EEG/EM is thin: only 3 core)?

---

## 7. Core papers (159)

| id | title | year | venue | access |
|---|---|---:|---|---|
| aslam2026-ttsdfar | TTSD-FAR: Test-Time Self-Distillation with Fisher-Anchored Restoration for Missing-Modality Emotion  | 2026 | preprint | full |
| aung2026-crosscultural | Cross-Cultural Differences and Similarities in EEG-Eye Emotion Recognition Across Four Groups | 2026 | IEEE International Conference on Acous | abstract-only |
| chen2026-beyond | Beyond Subject Independence: Counterbalanced Evaluation Reveals Stimulus Dependence in EEG Emotion R | 2026 | preprint | full |
| chen2026-testtime | Test-Time Logit Prompting for Source-Free Missing Modality Adaptation | 2026 | preprint | full |
| gerster2026-stimulus | Stimulus identity rather than emotion drives EEG classification on the FACED dataset | 2026 | preprint | abstract-only |
| hong2026-domain | Domain Incremental Learning for EEG Based Multimodal Emotion Recognition | 2026 | IEEE International Conference on Multi | abstract-only |
| hou2026-biokd | BioKD: Selective Physiology-to-Video Knowledge Distillation via Reliability Gate for Emotion Recogni | 2026 | preprint | full |
| hu2026-gracd | GRACD: Group-wise reliability-aware cross-modal distillation for eye-movement emotion recognition | 2026 | Journal of King Saud University - Comp | abstract-only |
| imtiaz2026-enhanced | An Enhanced Source-Free Unsupervised Domain Adaptation Framework for Cross-Dataset EEG Emotion Recog | 2026 | preprint | full |
| imtiaz2026-practical | Toward Practical Emotion Recognition: An Unsupervised Source-Free Approach for EEG Domain Adaptation | 2026 | IEEE Transactions on Affective Computi | full |
| jang2026-crossmodal | Cross-Modal Knowledge Distillation with EEG-Guided Curriculum Learning for Emotion Recognition | 2026 | preprint | abstract-only |
| jimenezguarneros2026-jdarsdb | JDA-RSDB: a multimodal domain adaptation method for cross-session emotion recognition from EEG and e | 2026 | Cognitive Neurodynamics | none |
| kan2026-cmcrd | CMCRD: Cross-Modal Contrastive Representation Distillation for Emotion Recognition | 2026 | IEEE Transactions on Affective Computi | full |
| latif2026-crosssubject | Cross-subject EEG emotion recognition: A protocol-normalized systematic review and meta-analysis of  | 2026 | Neurocomputing | none |
| lee2026-testtime | Test-Time Adaptation for EEG Foundation Models: A Systematic Study under Real-World Distribution Shi | 2026 | Proceedings of Machine Learning Resear | full |
| li2026-bridging | Bridging Modalities via Progressive Re-alignment for Multimodal Test-Time Adaptation | 2026 | Proceedings of the AAAI Conference on  | full |
| li2026-calibrating | Calibrating Multimodal Test-Time Adaptation under Reliability and Availability Modality Shifts | 2026 | preprint | full |
| li2026-feelafnirseeg | FEEL:AfNIRS–EEG Emotion Dataset and Benchmark Library | 2026 | IEEE Transactions on Affective Computi | abstract-only |
| li2026-joint | Joint learning across multi-source datasets for multi-modal emotion recognition under missing modali | 2026 | Journal of Computational Design and En | abstract-only |
| li2026-msfl | MS²FL: Modality-shared and Modality-specific Feature Learning for Multimodal Emotion Recognition | 2026 | ACM Transactions on Autonomous and Ada | abstract-only |
| lin2026-missmacbench | MissMAC-Bench: Building Solid Benchmark for Missing Modality Issue in Robust Multimodal Affective Co | 2026 | Findings of the Association for Comput | full |
| liu2026-crossmodal | Cross-Modal Joint Quantization for Emotion Recognition With Arbitrarily Missing Modalities | 2026 | IEEE Transactions on Affective Computi | abstract-only |
| liu2026-libemer | Libemer: A Novel Benchmark and Algorithms Library for EEG-Based Multimodal Emotion Recognition | 2026 | IEEE International Conference on Acous | full |
| liu2026-unified | Unified Multimodal Representation Learning With Prototype Calibration for Cross-Subject Few-Shot Emo | 2026 | IEEE Transactions on Computational Soc | abstract-only |
| mohapatra2026-sourcelearned | Source-Learned Reliance for Selective Test-Time Adaptation of Multimodal Time Series | 2026 | preprint | full |
| morampudi2026-evaluationprotocol | Evaluation-Protocol Leakage in EEG-Based Emotion Recognition | 2026 | preprint | abstract-only |
| nguyen2026-up2d | UP2D: Uncertainty-aware progressive pseudo-label denoising for source-free domain adaptive medical i | 2026 | Neurocomputing | full |
| pandilova2026-participant | Participant identity and evaluation leakage in EEG-based emotion recognition | 2026 | Frontiers in Neuroinformatics | full |
| peng2026-reproducibility | Reproducibility archive for "Which AUC Is Your EEG Emotion-Recognition Paper Reporting?" | 2026 | preprint | abstract-only |
| sepahvand2026-distilling | Distilling Facial Emotional Cues into EEG Representations for Robust Emotion Recognition in Mental H | 2026 | preprint | full |
| shi2026-contextaware | Context-Aware Topological Distillation Graph Network for Asymmetric EEG-Eye Movement Emotion Recogni | 2026 | preprint | full |
| shu2026-testtime | Test-time Adaptive Hierarchical Co-enhanced Denoising Network for reliable multimodal classification | 2026 | Pattern Recognition | full |
| song2026-prototypeconstrained | Prototype-Constrained Domain Adaptation with Session Alignment for Cross-Subject Eye-Movement Emotio | 2026 | IEEE International Conference on Compu | abstract-only |
| sorodoc2026-quantifying | Quantifying Data Leakage in EEG Emotion Classification: A Four-Tier Evaluation Framework | 2026 | International Conference on System The | abstract-only |
| sugata2026-eegbased2 | EEG-Based Four-Level Fear Classification: Protocol-Dependent Performance and Variability in Few-Tria | 2026 | preprint | full |
| suo2026-checkpoint | Checkpoint Selection and Evaluation in EEG Emotion Recognition | 2026 | preprint | full |
| tan2026-testtime | Test-Time Adaptation and Domain Generalization in Multimodal Sentiment Analysis: From Laboratory to  | 2026 | Journal of Artificial Intelligence and | full |
| tang2026-hadua | HADUA: Hierarchical Attention and Dynamic Uniform Alignment for Robust Cross-Subject Emotion Recogni | 2026 | IEEE Journal of Biomedical and Health  | full |
| wang2026-hedn | HEDN: A Hard-Easy Dual Network with Source Reliability Assessment for Cross-Subject EEG Emotion Reco | 2026 | IEEE Journal of Biomedical and Health  | full |
| wang2026-ufama | UF-AMA: A unified framework for cross-domain emotion recognition via adaptive multimodal alignment | 2026 | preprint | full |
| wu2026-aligning | Aligning the Incomplete: Joint Distribution Calibration for Multimodal EEG-Eye Emotion Recognition | 2026 | preprint | full |
| wu2026-ideal | IDEAL: A Multimodal Domain Adaptation Framework for EEG-Eye Emotion Recognition | 2026 | preprint | full |
| xiao2026-sourcefree | Source-Free Domain Adaptation for EEG Emotion Recognition via Multi-Granularity Contrastive Learning | 2026 | Lecture notes in computer science | none |
| xu2026-how | How Much of Cross-Subject EEG Emotion Recognition Is Stimulus Memorization? | 2026 | preprint | full |
| xu2026-uncertaintyaware | Uncertainty-Aware Dual-Teacher Distillation With Latent Autoregressive Regularization for Modality-I | 2026 | IEEE Transactions on Affective Computi | abstract-only |
| zhengyuan2026-reproducibility | Reproducibility archive for "LEAP: a leakage-asserted evaluation protocol for EEG decoding pipelines | 2026 | preprint | abstract-only |
| bingtao2025-prodg | ProDG: A proxy-domain-guiding strategy for multi-source-free domain adaptation in EEG emotion recogn | 2025 | Knowledge-Based Systems | none |
| chen2025-deeply | Deeply Coupling EEG Signals and Eye Movements for Multi-Modal and Region-Aware Emotion Recognition | 2025 | IEEE International Conference on Acous | abstract-only |
| cui2025-physiosync | PhysioSync: Temporal and Cross-Modal Contrastive Learning Inspired by Physiological Synchronization  | 2025 | IEEE Transactions on Computational Soc | full |
| fu2025-threestage | Three-Stage Progressive Learning for Simplifying Multimodal Emotion Recognition with Single-Modality | 2025 | International Conference on Electronic | abstract-only |
| guo2025-bridging | Bridging the Gap for Test-Time Multimodal Sentiment Analysis | 2025 | Proceedings of the AAAI Conference on  | full |
| guo2025-smoothing | Smoothing the Shift: Towards Stable Test-Time Adaptation under Complex Multimodal Noises | 2025 | International Conference on Learning R | full |
| huang2025-novel | A Novel Conditional Adversarial Domain Adaptation Network for EEG Cross-Subject Emotion Recognition | 2025 | IEEE Transactions on Affective Computi | abstract-only |
| jia2025-crossmodal | Cross-Modal Knowledge Distillation for Enhanced Unimodal Emotion Recognition | 2025 | IEEE Transactions on Affective Computi | abstract-only |
| jia2025-multimodal2 | A Multimodal BiMamba Network with Test-Time Adaptation for Emotion Recognition Based on Physiologica | 2025 | neural information processing systems | full |
| jimenezguarneros2025-multimodal | Multimodal Semi-Supervised Domain Adaptation Using Cross-Modal Learning and Joint Distribution Align | 2025 | IEEE Transactions on Instrumentation a | abstract-only |
| jimenezguarneros2025-multimodal2 | Multi-modal supervised domain adaptation with a multi-level alignment strategy and consistent decisi | 2025 | Knowledge-Based Systems | none |
| kukhilava2025-evaluation | Evaluation in EEG Emotion Recognition: State-of-the-Art Review and Unified Framework | 2025 | preprint | full |
| lei2025-impact2 | Impact of Trial-wise and Test Data Leakage on EEG-Based Emotion Classification | 2025 | CEUR Workshop Proceedings | full |
| lei2025-twolevel | Two-Level Test-Time Adaptation in Multimodal Learning | 2025 | International Joint Conference on Neur | abstract-only |
| li2025-neurogazedistill | NeuroGaze-Distill: Brain-informed Distillation and Depression-Inspired Geometric Priors for Robust F | 2025 | preprint | full |
| li2025-spdim | SPDIM: Source-Free Unsupervised Conditional and Label Shift Adaptation in EEG | 2025 | International Conference on Learning R | full |
| liu2025-libeer | LibEER: A Comprehensive Benchmark and Algorithm Library for EEG-Based Emotion Recognition | 2025 | IEEE Transactions on Affective Computi | full |
| liu2025-multitosingle | Multi-to-Single: Reducing Multimodal Dependency in Emotion Recognition Through Contrastive Learning | 2025 | Proceedings of the AAAI Conference on  | abstract-only |
| liu2025-srplsfda | SRPL-SFDA: Sam-Guided Reliable Pseudo-Labels For Source-Free Domain Adaptation in medical image segm | 2025 | Neurocomputing | full |
| nguyen2025-micga | Mi-CGA: Cross-modal Graph Attention Network for robust emotion recognition in the presence of incomp | 2025 | Neurocomputing | none |
| ramazanova2025-test | Test Time Adaptation for Combating Missing Modalities in Egocentric Videos | 2025 | International Conference on Learning R | full |
| shao2025-pfctta | PFC-TTA: Parameter-Free Classifier for Test Time Adaptation in Emotion Recognition | 2025 | International Joint Conference on Neur | abstract-only |
| tang2025-udadda | UDA-DDA: Unsupervised domain adaptation with dynamic distribution alignment network for emotion reco | 2025 | Neurocomputing | full |
| wang2025-contrastive | A contrastive self-supervised learning method for source-free EEG emotion recognition | 2025 | User Modeling and User-Adapted Interac | none |
| wang2025-dualmaxup | Dual-Maxup: A Dual-Maximization Data Augmentation Approach for Cross-Subject EEG Emotion Recognition | 2025 | IEEE International Conference on Bioin | abstract-only |
| wang2025-emotion2 | An Emotion Recognition Framework via Cross-modal Alignment of EEG and Eye Movement Data | 2025 | preprint | full |
| wang2025-partitionthenadapt | Partition-Then-Adapt: Combating Prediction Bias for Reliable Multi-Modal Test-Time Adaptation | 2025 | neural information processing systems | full |
| wu2025-crossmodal | A Cross-Modal Densely Guided Knowledge Distillation Based on Modality Rebalancing Strategy for Enhan | 2025 | International Joint Conference on Arti | full |
| xie2025-platotta | PLATO-TTA: Prototype-Guided Pseudo-Labeling and Adaptive Tuning for Multi-Modal Test-Time Adaptation | 2025 | ACM International Conference on Multim | abstract-only |
| xin2025-mocernet | MoCERNet: A Modality-Complete Modeling Framework for Emotion Recognition in Physiological Signals un | 2025 | ACM International Conference on Multim | abstract-only |
| ye2025-tpcamda | TPC-AMDA: Augmented Multi-Source Domain Adaptation Based on TreePurgeCluster for Cross-Subject EEG E | 2025 | IEEE International Conference on Bioin | abstract-only |
| zhang2025-analytic | Analytic Continual Test-Time Adaptation for Multi-Modality Corruption | 2025 | ACM International Conference on Multim | full |
| zhang2025-iplc | IPLC+: SAM-Guided Iterative Pseudo Label Correction for Source-Free Domain Adaptation in Medical Ima | 2025 | IEEE Journal of Biomedical and Health  | abstract-only |
| zhong2025-robust | Towards Robust Multimodal Emotion Recognition under Missing Modalities and Distribution Shifts | 2025 | preprint | full |
| zhu2025-multimodal | Multi-Modal Cross-Subject Emotion Feature Alignment and Recognition With EEG and Eye Movements | 2025 | IEEE Transactions on Affective Computi | abstract-only |
| anubhav2024-across | Across Trials vs Subjects vs Contexts: A Multi-Reservoir Computing Approach for EEG Variations in Em | 2024 | INTERNATIONAL CONFERENCE ON MULTIMODAL | abstract-only |
| aslam2024-multi | Multi Teacher Privileged Knowledge Distillation for Multimodal Expression Recognition | 2024 | preprint | full |
| chen2024-comprehensive | Comprehensive Multisource Learning Network for Cross-Subject Multimodal Emotion Recognition | 2024 | IEEE Transactions on Emerging Topics i | abstract-only |
| fu2024-crossmodal | Cross-Modal Guiding Neural Network for Multimodal Emotion Recognition From EEG and Eye Movement Sign | 2024 | IEEE Journal of Biomedical and Health  | abstract-only |
| gong2024-ciabl | CiABL: Completeness-Induced Adaptative Broad Learning for Cross-Subject Emotion Recognition With EEG | 2024 | IEEE Transactions on Affective Computi | abstract-only |
| guo2024-multimodal | Multimodal Prompt Learning with Missing Modalities for Sentiment Analysis and Emotion Recognition | 2024 | Proceedings of the conference - Associ | full |
| imtiaz2024-enhanced | Enhanced cross-dataset electroencephalogram-based emotion recognition using unsupervised domain adap | 2024 | Computers in Biology and Medicine | full |
| jiang2024-functional | Functional Emotion Transformer for EEG-Assisted Cross-Modal Emotion Recognition | 2024 | IEEE International Conference on Acous | abstract-only |
| jiang2024-seedvii | SEED-VII: A Multimodal Dataset of Six Basic Emotions With Continuous Labels for Emotion Recognition | 2024 | IEEE Transactions on Affective Computi | abstract-only |
| jimenezguarneros2024-cfdacsf | CFDA-CSF: A Multi-Modal Domain Adaptation Method for Cross-Subject Emotion Recognition | 2024 | IEEE Transactions on Affective Computi | abstract-only |
| jimenezguarneros2024-mmda | MMDA: A Multimodal and Multisource Domain Adaptation Method for Cross-Subject Emotion Recognition Fr | 2024 | IEEE Transactions on Computational Soc | abstract-only |
| liu2024-contrastive | Contrastive Learning Based Modality-Invariant Feature Acquisition for Robust Multimodal Emotion Reco | 2024 | IEEE Transactions on Affective Computi | abstract-only |
| liu2024-vbhgnn | VBH-GNN: Variational Bayesian Heterogeneous Graph Neural Networks for Cross-subject Emotion Recognit | 2024 | International Conference on Learning R | full |
| sarikaya2024-modality | Modality- and Subject-Aware Emotion Recognition Using Knowledge Distillation | 2024 | IEEE Access | abstract-only |
| wang2024-dmmr | DMMR: Cross-Subject Domain Generalization for EEG-Based Emotion Recognition via Denoising Mixed Mutu | 2024 | Proceedings of the AAAI Conference on  | abstract-only |
| wang2024-eeg | From EEG to Eye Movements: Cross-Modal Emotion Recognition Using Constrained Adversarial Network Wit | 2024 | IEEE Transactions on Affective Computi | abstract-only |
| wimpff2024-calibrationfree | Calibration-free online test-time adaptation for electroencephalography motor imagery decoding | 2024 | International Winter Conference on Bra | full |
| yang2024-testtime | Test-time Adaptation against Multi-modal Reliability Bias | 2024 | International Conference on Learning R | full |
| ye2024-semisupervised | Semi-Supervised Dual-Stream Self-Attentive Adversarial Graph Contrastive Learning for Cross-Subject  | 2024 | IEEE Transactions on Affective Computi | full |
| zhang2024-llmenhanced | LLM-Enhanced Multi-Teacher Knowledge Distillation for Modality-Incomplete Emotion Recognition in Dai | 2024 | IEEE Journal of Biomedical and Health  | abstract-only |
| zhao2024-stable | Stable Neighbor Denoising for Source-free Domain Adaptive Segmentation | 2024 | IEEE Computer Society Conference on Co | full |
| zhou2024-eegmatch | EEGMatch: Learning With Incomplete Labels for Semisupervised EEG-Based Cross-Subject Emotion Recogni | 2024 | IEEE Transactions on Neural Networks a | full |
| zhu2024-eegeye | EEG-eye movement based subject dependence, cross-subject, and cross-session emotion recognition with | 2024 | Expert Systems with Applications | none |
| aslam2023-privileged | Privileged Knowledge Distillation for Dimensional Emotion Recognition in the Wild | 2023 | IEEE/CVF Conference on Computer Vision | abstract-only |
| dobler2023-robust | Robust Mean Teacher for Continual and Gradual Test-Time Adaptation | 2023 | IEEE Computer Society Conference on Co | full |
| fu2023-novel | A novel feature fusion network for multimodal emotion recognition from EEG and eye movement signals | 2023 | Frontiers in Neuroscience | full |
| gong2023-crosscultural | Cross-Cultural Emotion Recognition With EEG and Eye Movement Signals Based on Multiple Stacked Broad | 2023 | IEEE Transactions on Computational Soc | abstract-only |
| huai2023-contextaware | Context-Aware Pseudo-label Refinement for Source-Free Domain Adaptive Fundus Image Segmentation | 2023 | Lecture notes in computer science | full |
| jiang2023-multimodal | Multimodal Adaptive Emotion Transformer with Flexible Modality Inputs on A Novel Dataset with Contin | 2023 | ACM International Conference on Multim | abstract-only |
| jimenezguarneros2023-crosssubject | Cross-Subject EEG-Based Emotion Recognition via Semisupervised Multisource Joint Distribution Adapta | 2023 | IEEE Transactions on Instrumentation a | abstract-only |
| jin2023-graph | Graph to Grid: Learning Deep Representations for Multimodal Emotion Recognition | 2023 | ACM International Conference on Multim | abstract-only |
| karim2023-csfda | C-SFDA: A Curriculum Learning Aided Self-Training Framework for Efficient Source Free Domain Adaptat | 2023 | IEEE Computer Society Conference on Co | full |
| li2023-enhancing | Enhancing and Adapting in the Clinic: Source-Free Unsupervised Domain Adaptation for Medical Image E | 2023 | IEEE Transactions on Medical Imaging | full |
| li2023-msfran | MS-FRAN: A Novel Multi-Source Domain Adaptation Method for EEG-Based Emotion Recognition | 2023 | IEEE Journal of Biomedical and Health  | abstract-only |
| li2023-ttime | T-TIME: Test-Time Information Maximization Ensemble for Plug-and-Play BCIs | 2023 | IEEE Transactions on Biomedical Engine | full |
| litrico2023-guiding | Guiding Pseudo-labels with Uncertainty Estimation for Source-free Unsupervised Domain Adaptation | 2023 | IEEE Computer Society Conference on Co | full |
| liu2023-decoupled | Decoupled Unbiased Teacher for Source-Free Domain Adaptive Medical Object Detection | 2023 | IEEE Transactions on Neural Networks a | abstract-only |
| liu2023-emotionkd | EmotionKD: A Cross-Modal Knowledge Distillation Framework for Emotion Recognition Based on Physiolog | 2023 | ACM International Conference on Multim | abstract-only |
| liu2023-multitask | A Multitask Framework for Emotion Recognition Using EEG and Eye Movement Signals with Adversarial Tr | 2023 | IEEE International Conference on Bioin | abstract-only |
| liu2023-transformerbased | Transformer-Based Domain Adaptation for Multi-Modal Emotion Recognition in Response to Game Animatio | 2023 | IEEE International Conference on Bioin | abstract-only |
| tang2023-sourcefree2 | Source-Free Domain Adaptive Fundus Image Segmentation with Class-Balanced Mean Teacher | 2023 | Lecture notes in computer science | full |
| tao2023-local | Local domain generalization with low-rank constraint for EEG-based emotion recognition | 2023 | Frontiers in Neuroscience | full |
| wang2023-incomplete | Incomplete Multimodality-Diffused Emotion Recognition | 2023 | neural information processing systems | full |
| wu2023-uplsfda | UPL-SFDA: Uncertainty-Aware Pseudo Label Guided Source-Free Domain Adaptation for Medical Image Segm | 2023 | IEEE Transactions on Medical Imaging | full |
| zhou2023-prpl | PR-PL: A Novel Prototypical Representation Based Pairwise Learning Framework for Emotion Recognition | 2023 | IEEE Transactions on Affective Computi | full |
| zuo2023-exploiting | Exploiting Modality-Invariant Feature for Robust Multimodal Emotion Recognition with Missing Modalit | 2023 | IEEE International Conference on Acous | full |
| bethge2022-exploiting | Exploiting Multiple EEG Data Domains with Adversarial Learning | 2022 | Annual International Conference of the | full |
| chen2022-contrastive | Contrastive Test-Time Adaptation | 2022 | IEEE Computer Society Conference on Co | full |
| chen2022-multimodal | Multimodal EEG Emotion Recognition Based on the Attention Recurrent Graph Convolutional Network | 2022 | Information | full |
| chu2022-denoised | Denoised Maximum Classiﬁer Discrepancy for Source-Free Unsupervised Domain Adaptation | 2022 | Proceedings of the AAAI Conference on  | abstract-only |
| goyal2022-test | Test Time Adaptation Via Conjugate Pseudo-Labels | 2022 | neural information processing systems | full |
| jonghyun2022-confidence | Confidence Score for Source-Free Unsupervised Domain Adaptation | 2022 | International Conference on Machine Le | full |
| li2022-adaptive | Adaptive Pseudo Labeling for Source-Free Domain Adaptation in Medical Image Segmentation | 2022 | IEEE International Conference on Acous | abstract-only |
| li2022-benchmarking | Benchmarking Domain Generalization on EEG-based Emotion Recognition | 2022 | preprint | full |
| li2022-dynamic | Dynamic Domain Adaptation for Class-Aware Cross-Subject and Cross-Session EEG Emotion Recognition | 2022 | IEEE Journal of Biomedical and Health  | abstract-only |
| liu2022-comparing | Comparing Recognition Performance and Robustness of Multimodal Deep Learning Models for Multimodal E | 2022 | IEEE Transactions on Cognitive and Dev | abstract-only |
| liu2022-identifying | Identifying similarities and differences in emotion recognition with EEG and eye movements among Chi | 2022 | Journal of Neural Engineering | abstract-only |
| yang2022-attracting | Attracting and Dispersing: A Simple Approach for Source-Free Domain Adaptation | 2022 | neural information processing systems | full |
| zhang2022-divide | Divide and Contrast: Source-Free Domain Adaptation Via Adaptive Contrastive Learning | 2022 | neural information processing systems | full |
| zhang2022-visualtoeeg | Visual-to-EEG cross-modal knowledge distillation for continuous emotion recognition | 2022 | Pattern Recognition | abstract-only |
| chen2021-msmda | MS-MDA: Multisource Marginal Distribution Adaptation for Cross-Subject and Cross-Session EEG Emotion | 2021 | Frontiers in Neuroscience | full |
| chen2021-sourcefree | Source-Free Domain Adaptive Fundus Image Segmentation with Denoised Pseudo-Labeling | 2021 | Lecture notes in computer science | full |
| song2021-variational | Variational Instance-Adaptive Graph for EEG Emotion Recognition | 2021 | IEEE Transactions on Affective Computi | abstract-only |
| wang2021-emotion | Emotion Transformer Fusion: Complementary Representation Properties of EEG and Eye Movements on Reco | 2021 | IEEE International Conference on Bioin | abstract-only |
| wang2021-tent | Tent: Fully Test-time Adaptation by Entropy Minimization | 2021 | International Conference on Learning R | full |
| yan2021-simplifying | Simplifying Multimodal Emotion Recognition with Single Eye Movement Modality | 2021 | ACM International Conference on Multim | full |
| yang2021-exploiting | Exploiting the Intrinsic Neighborhood Structure for Source-free Domain Adaptation | 2021 | neural information processing systems | full |
| zhao2021-missing | Missing Modality Imagination Network for Emotion Recognition with Uncertain Missing Modalities | 2021 |  | full |
| liang2020-really | Do We Really Need to Access the Source Data? Source Hypothesis Transfer for Unsupervised Domain Adap | 2020 | International Conference on Machine Le | full |
| nath2020-comparative | A Comparative Study of Subject-Dependent and Subject-Independent Strategies for EEG-Based Emotion Re | 2020 | International Conference on Compute an | abstract-only |
| zhong2020-eegbased | EEG-Based Emotion Recognition Using Regularized Graph Neural Networks | 2020 | IEEE Transactions on Affective Computi | full |
| guo2019-multimodal | Multimodal Emotion Recognition from Eye Image, Eye Movement and EEG Using Deep Neural Networks | 2019 | Annual International Conference of the | abstract-only |
| li2019-classification | Classification of Five Emotions from EEG and Eye Movement Signals: Discrimination Ability and Stabil | 2019 | International IEEE/EMBS Conference on  | abstract-only |
| zhao2019-classification | Classification of Five Emotions from EEG and Eye Movement Signals: Complementary Representation Prop | 2019 | International IEEE/EMBS Conference on  | abstract-only |
| li2018-bihemisphere | A Bi-Hemisphere Domain Adversarial Neural Network Model for EEG Emotion Recognition | 2018 | IEEE Transactions on Affective Computi | abstract-only |
| zheng2018-emotionmeter | EmotionMeter: A Multimodal Framework for Recognizing Human Emotions | 2018 | IEEE Transactions on Cybernetics | abstract-only |
| zheng2017-identifying | Identifying Stable Patterns over Time for Emotion Recognition from EEG | 2017 | IEEE Transactions on Affective Computi | full |
| zheng2015-investigating | Investigating Critical Frequency Bands and Channels for EEG-Based Emotion Recognition with Deep Neur | 2015 | IEEE Transactions on Autonomous Mental | abstract-only |

## 8. Core papers without full text (76)

| id | title | year | link |
|---|---|---:|---|
| aung2026-crosscultural | Cross-Cultural Differences and Similarities in EEG-Eye Emotion Recognition Acros | 2026 | https://doi.org/10.1109/icassp55912.2026.11464152 |
| gerster2026-stimulus | Stimulus identity rather than emotion drives EEG classification on the FACED dat | 2026 | https://doi.org/10.64898/2026.06.12.731889 |
| hong2026-domain | Domain Incremental Learning for EEG Based Multimodal Emotion Recognition | 2026 | https://doi.org/10.1109/icme66108.2026.11791633 |
| hu2026-gracd | GRACD: Group-wise reliability-aware cross-modal distillation for eye-movement em | 2026 | https://doi.org/10.1007/s44443-026-01477-w |
| jang2026-crossmodal | Cross-Modal Knowledge Distillation with EEG-Guided Curriculum Learning for Emoti | 2026 | https://doi.org/10.2139/ssrn.6788057 |
| jimenezguarneros2026-jdarsdb | JDA-RSDB: a multimodal domain adaptation method for cross-session emotion recogn | 2026 | https://doi.org/10.1007/s11571-026-10447-x |
| latif2026-crosssubject | Cross-subject EEG emotion recognition: A protocol-normalized systematic review a | 2026 | https://doi.org/10.1016/j.neucom.2026.135987 |
| li2026-feelafnirseeg | FEEL:AfNIRS–EEG Emotion Dataset and Benchmark Library | 2026 | https://doi.org/10.1109/taffc.2026.3733456 |
| li2026-joint | Joint learning across multi-source datasets for multi-modal emotion recognition  | 2026 | https://doi.org/10.1093/jcde/qwag005 |
| li2026-msfl | MS²FL: Modality-shared and Modality-specific Feature Learning for Multimodal Emo | 2026 | https://doi.org/10.1145/3836771 |
| liu2026-crossmodal | Cross-Modal Joint Quantization for Emotion Recognition With Arbitrarily Missing  | 2026 | https://doi.org/10.1109/taffc.2026.3711565 |
| liu2026-unified | Unified Multimodal Representation Learning With Prototype Calibration for Cross- | 2026 | https://doi.org/10.1109/tcss.2026.3674085 |
| morampudi2026-evaluationprotocol | Evaluation-Protocol Leakage in EEG-Based Emotion Recognition | 2026 | https://doi.org/10.5281/zenodo.22288315 |
| peng2026-reproducibility | Reproducibility archive for "Which AUC Is Your EEG Emotion-Recognition Paper Rep | 2026 | https://doi.org/10.5281/zenodo.24087580 |
| song2026-prototypeconstrained | Prototype-Constrained Domain Adaptation with Session Alignment for Cross-Subject | 2026 | https://doi.org/10.1109/dlcv69906.2026.11635729 |
| sorodoc2026-quantifying | Quantifying Data Leakage in EEG Emotion Classification: A Four-Tier Evaluation F | 2026 | https://doi.org/10.1109/icstcc70941.2026.11801623 |
| xiao2026-sourcefree | Source-Free Domain Adaptation for EEG Emotion Recognition via Multi-Granularity  | 2026 | https://doi.org/10.1007/978-981-92-3432-5_5 |
| xu2026-uncertaintyaware | Uncertainty-Aware Dual-Teacher Distillation With Latent Autoregressive Regulariz | 2026 | https://doi.org/10.1109/taffc.2026.3734805 |
| zhengyuan2026-reproducibility | Reproducibility archive for "LEAP: a leakage-asserted evaluation protocol for EE | 2026 | https://doi.org/10.5281/zenodo.20724804 |
| bingtao2025-prodg | ProDG: A proxy-domain-guiding strategy for multi-source-free domain adaptation i | 2025 | https://doi.org/10.1016/j.knosys.2025.114318 |
| chen2025-deeply | Deeply Coupling EEG Signals and Eye Movements for Multi-Modal and Region-Aware E | 2025 | https://doi.org/10.1109/icassp49660.2025.10888584 |
| fu2025-threestage | Three-Stage Progressive Learning for Simplifying Multimodal Emotion Recognition  | 2025 | https://doi.org/10.1109/eicars68214.2025.11320234 |
| huang2025-novel | A Novel Conditional Adversarial Domain Adaptation Network for EEG Cross-Subject  | 2025 | https://doi.org/10.1109/taffc.2025.3588873 |
| jia2025-crossmodal | Cross-Modal Knowledge Distillation for Enhanced Unimodal Emotion Recognition | 2025 | https://doi.org/10.1109/taffc.2025.3583594 |
| jimenezguarneros2025-multimodal | Multimodal Semi-Supervised Domain Adaptation Using Cross-Modal Learning and Join | 2025 | https://doi.org/10.1109/tim.2025.3551924 |
| jimenezguarneros2025-multimodal2 | Multi-modal supervised domain adaptation with a multi-level alignment strategy a | 2025 | https://doi.org/10.1016/j.knosys.2025.113238 |
| lei2025-twolevel | Two-Level Test-Time Adaptation in Multimodal Learning | 2025 | https://doi.org/10.1109/ijcnn64981.2025.11228216 |
| liu2025-multitosingle | Multi-to-Single: Reducing Multimodal Dependency in Emotion Recognition Through C | 2025 | https://doi.org/10.1609/aaai.v39i2.32134 |
| nguyen2025-micga | Mi-CGA: Cross-modal Graph Attention Network for robust emotion recognition in th | 2025 | https://doi.org/10.1016/j.neucom.2025.129342 |
| shao2025-pfctta | PFC-TTA: Parameter-Free Classifier for Test Time Adaptation in Emotion Recogniti | 2025 | https://doi.org/10.1109/ijcnn64981.2025.11227210 |
| wang2025-contrastive | A contrastive self-supervised learning method for source-free EEG emotion recogn | 2025 | https://doi.org/10.1007/s11257-024-09424-y |
| wang2025-dualmaxup | Dual-Maxup: A Dual-Maximization Data Augmentation Approach for Cross-Subject EEG | 2025 | https://doi.org/10.1109/bibm66473.2025.11357119 |
| xie2025-platotta | PLATO-TTA: Prototype-Guided Pseudo-Labeling and Adaptive Tuning for Multi-Modal  | 2025 | https://doi.org/10.1145/3746027.3755793 |
| xin2025-mocernet | MoCERNet: A Modality-Complete Modeling Framework for Emotion Recognition in Phys | 2025 | https://doi.org/10.1145/3746027.3755354 |
| ye2025-tpcamda | TPC-AMDA: Augmented Multi-Source Domain Adaptation Based on TreePurgeCluster for | 2025 | https://doi.org/10.1109/bibm66473.2025.11357061 |
| zhang2025-iplc | IPLC+: SAM-Guided Iterative Pseudo Label Correction for Source-Free Domain Adapt | 2025 | https://doi.org/10.1109/jbhi.2025.3613497 |
| zhu2025-multimodal | Multi-Modal Cross-Subject Emotion Feature Alignment and Recognition With EEG and | 2025 | https://doi.org/10.1109/taffc.2025.3554399 |
| anubhav2024-across | Across Trials vs Subjects vs Contexts: A Multi-Reservoir Computing Approach for  | 2024 | https://doi.org/10.1145/3678957.3685730 |
| chen2024-comprehensive | Comprehensive Multisource Learning Network for Cross-Subject Multimodal Emotion  | 2024 | https://doi.org/10.1109/tetci.2024.3406422 |
| fu2024-crossmodal | Cross-Modal Guiding Neural Network for Multimodal Emotion Recognition From EEG a | 2024 | https://doi.org/10.1109/jbhi.2024.3419043 |
| gong2024-ciabl | CiABL: Completeness-Induced Adaptative Broad Learning for Cross-Subject Emotion  | 2024 | https://doi.org/10.1109/taffc.2024.3392791 |
| jiang2024-functional | Functional Emotion Transformer for EEG-Assisted Cross-Modal Emotion Recognition | 2024 | https://doi.org/10.1109/icassp48485.2024.10446937 |
| jiang2024-seedvii | SEED-VII: A Multimodal Dataset of Six Basic Emotions With Continuous Labels for  | 2024 | https://doi.org/10.1109/taffc.2024.3485057 |
| jimenezguarneros2024-cfdacsf | CFDA-CSF: A Multi-Modal Domain Adaptation Method for Cross-Subject Emotion Recog | 2024 | https://doi.org/10.1109/taffc.2024.3357656 |
| jimenezguarneros2024-mmda | MMDA: A Multimodal and Multisource Domain Adaptation Method for Cross-Subject Em | 2024 | https://doi.org/10.1109/tcss.2024.3519300 |
| liu2024-contrastive | Contrastive Learning Based Modality-Invariant Feature Acquisition for Robust Mul | 2024 | https://doi.org/10.1109/taffc.2024.3378570 |
| sarikaya2024-modality | Modality- and Subject-Aware Emotion Recognition Using Knowledge Distillation | 2024 | https://doi.org/10.1109/access.2024.3452781 |
| wang2024-dmmr | DMMR: Cross-Subject Domain Generalization for EEG-Based Emotion Recognition via  | 2024 | https://doi.org/10.1609/aaai.v38i1.27819 |
| wang2024-eeg | From EEG to Eye Movements: Cross-Modal Emotion Recognition Using Constrained Adv | 2024 | https://doi.org/10.1109/taffc.2024.3524418 |
| zhang2024-llmenhanced | LLM-Enhanced Multi-Teacher Knowledge Distillation for Modality-Incomplete Emotio | 2024 | https://doi.org/10.1109/jbhi.2024.3470338 |
| zhu2024-eegeye | EEG-eye movement based subject dependence, cross-subject, and cross-session emot | 2024 | https://doi.org/10.1016/j.eswa.2024.124001 |
| aslam2023-privileged | Privileged Knowledge Distillation for Dimensional Emotion Recognition in the Wil | 2023 | https://doi.org/10.1109/cvprw59228.2023.00336 |
| gong2023-crosscultural | Cross-Cultural Emotion Recognition With EEG and Eye Movement Signals Based on Mu | 2023 | https://doi.org/10.1109/tcss.2023.3298324 |
| jiang2023-multimodal | Multimodal Adaptive Emotion Transformer with Flexible Modality Inputs on A Novel | 2023 | https://doi.org/10.1145/3581783.3613797 |
| jimenezguarneros2023-crosssubject | Cross-Subject EEG-Based Emotion Recognition via Semisupervised Multisource Joint | 2023 | https://doi.org/10.1109/tim.2023.3302938 |
| jin2023-graph | Graph to Grid: Learning Deep Representations for Multimodal Emotion Recognition | 2023 | https://doi.org/10.1145/3581783.3612074 |
| li2023-msfran | MS-FRAN: A Novel Multi-Source Domain Adaptation Method for EEG-Based Emotion Rec | 2023 | https://doi.org/10.1109/jbhi.2023.3311338 |
| liu2023-decoupled | Decoupled Unbiased Teacher for Source-Free Domain Adaptive Medical Object Detect | 2023 | https://doi.org/10.1109/tnnls.2023.3272389 |
| liu2023-emotionkd | EmotionKD: A Cross-Modal Knowledge Distillation Framework for Emotion Recognitio | 2023 | https://doi.org/10.1145/3581783.3612277 |
| liu2023-multitask | A Multitask Framework for Emotion Recognition Using EEG and Eye Movement Signals | 2023 | https://doi.org/10.1109/bibm58861.2023.10385505 |
| liu2023-transformerbased | Transformer-Based Domain Adaptation for Multi-Modal Emotion Recognition in Respo | 2023 | https://doi.org/10.1109/bibm58861.2023.10386020 |
| chu2022-denoised | Denoised Maximum Classiﬁer Discrepancy for Source-Free Unsupervised Domain Adapt | 2022 | https://doi.org/10.1609/aaai.v36i1.19925 |
| li2022-adaptive | Adaptive Pseudo Labeling for Source-Free Domain Adaptation in Medical Image Segm | 2022 | https://doi.org/10.1109/icassp43922.2022.9746286 |
| li2022-dynamic | Dynamic Domain Adaptation for Class-Aware Cross-Subject and Cross-Session EEG Em | 2022 | https://doi.org/10.1109/jbhi.2022.3210158 |
| liu2022-comparing | Comparing Recognition Performance and Robustness of Multimodal Deep Learning Mod | 2022 | https://doi.org/10.1109/tcds.2021.3071170 |
| liu2022-identifying | Identifying similarities and differences in emotion recognition with EEG and eye | 2022 | https://doi.org/10.1088/1741-2552/ac5c8d |
| zhang2022-visualtoeeg | Visual-to-EEG cross-modal knowledge distillation for continuous emotion recognit | 2022 | https://doi.org/10.1016/j.patcog.2022.108833 |
| song2021-variational | Variational Instance-Adaptive Graph for EEG Emotion Recognition | 2021 | https://doi.org/10.1109/taffc.2021.3064940 |
| wang2021-emotion | Emotion Transformer Fusion: Complementary Representation Properties of EEG and E | 2021 | https://doi.org/10.1109/bibm52615.2021.9669556 |
| nath2020-comparative | A Comparative Study of Subject-Dependent and Subject-Independent Strategies for  | 2020 | https://doi.org/10.1145/3388142.3388167 |
| guo2019-multimodal | Multimodal Emotion Recognition from Eye Image, Eye Movement and EEG Using Deep N | 2019 | https://doi.org/10.1109/embc.2019.8856563 |
| li2019-classification | Classification of Five Emotions from EEG and Eye Movement Signals: Discriminatio | 2019 | https://doi.org/10.1109/ner.2019.8716943 |
| zhao2019-classification | Classification of Five Emotions from EEG and Eye Movement Signals: Complementary | 2019 | https://doi.org/10.1109/ner.2019.8717055 |
| li2018-bihemisphere | A Bi-Hemisphere Domain Adversarial Neural Network Model for EEG Emotion Recognit | 2018 | https://doi.org/10.1109/taffc.2018.2885474 |
| zheng2018-emotionmeter | EmotionMeter: A Multimodal Framework for Recognizing Human Emotions | 2018 | https://doi.org/10.1109/tcyb.2018.2797176 |
| zheng2015-investigating | Investigating Critical Frequency Bands and Channels for EEG-Based Emotion Recogn | 2015 | https://doi.org/10.1109/tamd.2015.2431497 |