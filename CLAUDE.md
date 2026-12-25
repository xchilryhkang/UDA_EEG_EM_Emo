# Project rules

Read by every agent in this repo. Several Claude sessions work here at once, each in its own pane with one role. Agents exchange work **only through files** in the folders below, never through another pane's chat.

Only the **Project context** section at the end changes from project to project.

## Folder layout

```
<project root>/            # always start `claude` here, never in a subfolder
├── CLAUDE.md
├── .env                   # API keys, never committed, never printed
├── .claude/commands/      # role procedures (/lit-review, /former, /reviewer, /coder)
├── .claude/skills/        # tools the agents may use
├── literature/            # owned by lit-reviewer; layout defined in /lit-review
├── ideas/
│   ├── idea_vN.md         # one file per round
│   ├── reviews/round_NN.md
│   ├── REVIEW_STATE.json  # rounds, scores, verdicts
│   ├── plan_final.md      # accepted idea and experiment plan, frozen
│   └── amendments.md      # dated changes to the frozen plan
├── code/
│   ├── src/               # reusable code
│   ├── configs/           # one config per experiment
│   ├── scripts/           # entry points (train, eval, ...)
│   ├── results/<exp>/     # metrics and small tables (committed)
│   ├── outputs/           # checkpoints, large logs (gitignored)
│   └── data/              # datasets or links (gitignored)
├── paper/                 # manuscript
└── logs/decisions.md      # date, role, decision, reason
```

Other files and folders may exist; leave them alone unless the human asks.

## Rules

1. **Write only inside this project.** No files in temp folders or elsewhere on the machine.
2. **Stay in your lane.** Write only what your role owns (table below). Read anything.
3. **Never overwrite earlier work.** A new round or version is a new file.
4. **Cite evidence.** Claims about prior work name a paper id from `literature/papers.jsonl`. Never invent papers, numbers or quotes.
5. **Run code from `code/`.** Each run writes to `code/results/<exp>/`.
6. **Test sets are never used** for tuning or model selection. Use the splits fixed in `ideas/plan_final.md`.
7. **The accepted plan is frozen.** Changes go in `ideas/amendments.md`, dated, before any result is scored.
8. **Ask the human first** before deleting or moving files, installing packages, running jobs over 1 GPU-hour, or downloading large datasets.
9. **Secrets:** read keys from `.env` only; never print, log or commit them.
10. **Language:** reply to the human in the language of their message; write every project file in English.
11. Log important decisions and dead ends in `logs/decisions.md`.

## Roles

| Role | Writes | Reads first |
|---|---|---|
| lead | setup, folders, git, `.gitignore`, `logs/` | the human's request |
| lit-reviewer | `literature/` | Project context |
| former | `ideas/idea_vN.md`, `ideas/plan_final.md` | `literature/` outputs, latest review |
| reviewer | `ideas/reviews/`, `ideas/REVIEW_STATE.json` | latest idea, `literature/` |
| coder | `code/src/`, `code/configs/`, `code/scripts/` | `ideas/plan_final.md`, `amendments.md` |
| runner | `code/results/`, `code/outputs/` | configs |
| writer | `paper/` | `ideas/plan_final.md`, `code/results/` |

Each role's procedure is in `.claude/commands/<role>.md` and applies only after the human types `/<role>`. Do not follow another role's procedure. The lead never forms, reviews or judges ideas.

## Project context

- **Topic:** Source-free cross-subject domain adaptation (SFDA) for multimodal EEG and eye-movement (EM) emotion recognition, robust to unreliable or missing EM in the target subject.
- **Literature scope:** - **Literature scope:** 2019 to now (core: 2022 to now). Sub-areas: (1) cross-subject DA for EEG / EEG+EM emotion recognition (UDA, multi-source, semi-/supervised DA); (2) source-free DA and test-time adaptation — general (SHOT, NRC, AaD, TENT, AdaContrast, READ) and EEG-specific (ProDG, Imtiaz & Khan, AMFDA); (3) teacher–student pseudo-label denoising in SFDA (e.g., UP2D, DPL, CPR, CBMT in medical imaging); (4) missing-modality and privileged-information emotion recognition (GUARD, CMCRD, Multi-to-Single, BiM-TTA, MMIN, Mi-CGA); (5) multimodal TTA under unreliable modalities; (6) evaluation-protocol / benchmark papers (LibEER, cross-trial leakage, stimulus overlap in LOSO); (7) augmentation for physiological signals, incl. modality dropout and mixup for EEG/EM.

- **Benchmark datasets:** SEED-IV; SEED-V; SEED-VII; and SEED. Others as found (e.g., datasets with synchronized EEG + eye tracking).
- **Priority venues:** IEEE TAFFC, Knowledge-Based Systems, Parten Recognition, Neurocomputing, Information Fusion, IEEE TNNLS, IEEE JBHI, IEEE TNSRE, IEEE TCDS, IEEE TCSS, IEEE TIM, Neural Networks; conferences: NeurIPS, ICLR, ICML, CVPR/ICCV (SFDA/TTA methods), AAAI, IJCAI, ACM MM, MICCAI (pseudo-label SFDA), ICASSP, EMBC, IEEE BIBM.
- **Target venue:** IEEE TAFFC.
- **Extra sources:** none.
- **Key groups / authors:** (candidates — to confirm) BCMI Lab, SJTU (Bao-Liang Lu, Wei-Long Zheng); Magdiel Jiménez-Guarneros & Gibran Fuentes-Pineda (CFDA-CSF, MMDA, MACDB); Jinpeng Li / Yang Wu, SCUT (IDEAL, GUARD, MS-MDA); Dongrui Wu (TTA for EEG-BCI); Q. Zhu et al. (CSMM); Md Niaz Imtiaz & Naimul Khan (SF-UDA for EEG); B. Zhou, M. Xiang, Q. Ning (ProDG).
<!-- - **Compute:** <fill in, e.g. 1x RTX 4090 24 GB> -->