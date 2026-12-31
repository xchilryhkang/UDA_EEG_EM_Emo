# Clip swap: what is a shared clip worth to HADUA?

Plan and rule written on 2026-12-31, before any full run. Analysis only: nothing here goes in the main table.

## 1. Question

In the usual cross-subject setup the source persons and the target person watched **the same clips**. The idea to test: the shared clip is a hidden anchor. The target person's signal for clip 5 looks like the source persons' signal for clip 5, and that clip carries a label, so the target can be guessed right without the network knowing how the emotion looks in a new person. With new clips this anchor is gone.

1. **E:** how many points is a shared clip worth, with person, day and amount of data held equal?
2. **D:** does the alignment loss make a shared clip worth **more**?

Why the finished runs cannot answer this (HADUA with alignment, seed 0, 45 runs each, clip macro-F1):

| | Score | Source |
|---|---:|---|
| Seen clips | 79.98 | 14 persons, the **same day** as the target, 24 clips |
| Unseen clips | 64.62 | 14 persons, the **two other days**, 48 clips |

The gap of 15.4 points mixes three things: shared clips, same day, and amount of source data. It also says nothing about alignment. This experiment changes only the first one.

The finished weights could not settle it either (`../analysis_rough/clip_anchor.txt`): in the input, removing the watched clip from the source costs 9.6 points more than removing another clip of the same emotion; in the trained seen network only 0.8. Either the clips were learned into the weights during training, or the gap has another cause. Only new training with clips left out can tell.

## 2. Design

Unit: one person `k` and one day `j`, 15 x 3 = 45 units.

### 2.1 Halves

Each day has 24 clips, 6 per emotion. Within each emotion the clips are put in showing order: 1st, 3rd, 5th go to **half 1**, 2nd, 4th, 6th to **half 2**. Fixed, the same for every person. SEED-IV trial numbers:

| Day | Half | neutral | sad | fear | happy |
|---|---|---|---|---|---|
| 1 | 1 | 4, 7, 21 | 1, 10, 13 | 2, 11, 17 | 3, 19, 22 |
| 1 | 2 | 6, 9, 23 | 8, 12, 14 | 5, 15, 18 | 16, 20, 24 |
| 2 | 1 | 4, 7, 19 | 2, 16, 22 | 1, 8, 13 | 3, 10, 20 |
| 2 | 2 | 5, 14, 21 | 15, 18, 24 | 6, 11, 17 | 9, 12, 23 |
| 3 | 1 | 12, 19, 22 | 1, 8, 11 | 2, 10, 17 | 5, 7, 15 |
| 3 | 2 | 16, 20, 24 | 4, 9, 23 | 3, 13, 21 | 6, 14, 18 |

### 2.2 Two networks per unit

| | Source, labelled | Target, unlabelled |
|---|---|---|
| Network 1 | 14 other persons, day `j`, the 12 clips of half 1 | person `k`, day `j`, all 24 clips |
| Network 2 | 14 other persons, day `j`, the 12 clips of half 2 | the same |

### 2.3 Two versions

| Version | Loss |
|---|---|
| With alignment | CE + 1.0 x MMD + 0.1 x CMMD |
| Without | CE only; MMD and CMMD are 0, all else equal |

45 units x 2 networks x 2 versions = **180 runs**.

### 2.4 Settings, all as in the main HADUA runs

| Item | Value |
|---|---|
| Input | EEG 310 + eye 31, z-score per (person, day) |
| Length | 200 epochs, last epoch scored, no validation, nothing chosen on target scores |
| Steps | 6 batches of 128 per epoch, set by the target; so halving the source does not change the number of steps |
| Optimizer | Adam, weight decay 1e-3; lr 5e-3 encoders and classifier, 5e-2 attention |
| Seed | 0 (1 and 2 only if the rule in section 4 asks for them) |

Training and data code is `../run_seed4.py`, imported and not changed. Target labels are used only for scoring.

## 3. Scoring

**Step 1, one guess per clip.** For a clip, average the log probabilities of its windows and take the largest of the 4. Each network guesses all 24 clips of the target, so every clip has two guesses.

**Step 2, sort the guesses.**

| Clip belongs to | Guess of network 1 | Guess of network 2 |
|---|---|---|
| half 1 | **shared** (the clip was in the source) | new |
| half 2 | new | **shared** |

**Step 3, two lists of 24.** The *shared* list takes each clip's guess from the network whose source had it; the *new* list takes the other one. Example with 6 clips (made up):

| Clip | Half | True | Network 1 | Network 2 | Shared list | New list |
|---|---|---|---|---|---|---|
| 1 | 1 | happy | happy | fear | happy, right | fear, wrong |
| 2 | 2 | happy | happy | happy | happy, right | happy, right |
| 3 | 1 | sad | sad | sad | sad, right | sad, right |
| 4 | 2 | sad | neutral | sad | sad, right | neutral, wrong |
| 5 | 1 | fear | sad | sad | sad, wrong | sad, wrong |
| 6 | 2 | fear | fear | fear | fear, right | fear, right |
| | | | | | **5 of 6** | **3 of 6** |

**Step 4, one score per list:** macro-F1 over its 24 guesses (F1 per emotion, then the mean of the 4). Not one F1 per half: 12 clips are too few, and the halves are not equally hard. Clip accuracy is reported beside it.

**Step 5:**

- `E(k, j) = F1(shared list) - F1(new list)`; mean over the 3 days = one number per person.
- `D = E with alignment - E without`, per person. The same number read the other way: (alignment's gain on shared clips) - (its gain on new clips).
- Reported: mean of the 15 persons, 95% interval by bootstrap over persons (10,000 draws).

**What cancels in E.** Both lists hold the same 24 clips of the same person on the same day, so clip difficulty, person and day cancel. Each network gives 12 guesses to each list, so a better or worse network, or a slightly longer half, cancels as well. What is left: whether the clip was in the source.

## 4. Rule, fixed before the runs

On clip macro-F1. "Above 0" means that the whole 95% interval is above 0. E is that of the version with alignment.

| Result | Conclusion |
|---|---|
| E not above 0 | A shared clip is not shown to help. The 15-point gap may have other causes (same day, for example). |
| E above 0, D above 0 | Shared clips help, and alignment makes them worth more. The idea is supported for HADUA. |
| E above 0, D interval contains 0 | Shared clips help; no evidence that alignment adds to it, so it must not be blamed on alignment. If the mean of D is positive, seeds 1 and 2 of both versions are run and the same rule is applied once more to all 3 seeds; that second answer is final. |
| E above 0, D below 0 | Shared clips help, and alignment makes them worth **less**. The idea is wrong for HADUA. |

`--compare` applies this rule and prints the verdict.

## 5. How to run

Kaggle: private dataset with `seed4_features.npz` and `seed4_meta.csv` attached, GPU and Internet on, the same GPU type for both notebooks. About 1 h 10 min each (90 runs x about 47 s, the time of the earlier HADUA runs).

Notebook 1, with alignment, output `/kaggle/working/hadua_swap/`:

```
!rm -rf /kaggle/temp/repo && git clone -q --depth 1 https://github.com/xchilryhkang/UDA_EEG_EM_Emo.git /kaggle/temp/repo
!python -u /kaggle/temp/repo/code/baselines/HADUA/clip_swap/run_swap.py --save-model --pack
```

Notebook 2, without, output `/kaggle/working/hadua_swap_noalign/`:

```
!rm -rf /kaggle/temp/repo && git clone -q --depth 1 https://github.com/xchilryhkang/UDA_EEG_EM_Emo.git /kaggle/temp/repo
!python -u /kaggle/temp/repo/code/baselines/HADUA/clip_swap/run_swap.py --save-model --pack --no-align
```

The log must end with a summary that says `90 runs, 45 pairs, 15 persons, seeds [0]`. If a session stops early, copy the folder back to the same place and run again: finished runs are skipped.

Then put both folders in `code/outputs/` and, from `code/`:

```
python baselines/HADUA/clip_swap/run_swap.py --compare
```

More seeds, only if the rule asks: add `--seeds 1 2` and join the `runs.jsonl` files.

| File in the output folder | Content |
|---|---|
| `runs.jsonl` | one line per run: guesses and log probabilities of the 24 clips, which clips were in the source, losses, settings. **Enough for every number here** |
| `summary.txt`, `per_person.csv`, `per_pair.csv` | shared, new and E for this version |
| `compare.txt` | E of both versions, D, verdict (in `hadua_swap/`) |
| `preds.zip` | window logits every 10 epochs |
| `models.zip` | final weights, `k<person>_j<day>_h<half>_seed<seed>.pt`, about 110 MB |

## 6. Checks

`code/tests/test_hadua_swap.py`, run from `code/`:

1. The halves do not overlap, cover the 24 clips, have 3 clips per emotion, and are the same for every person.
2. The source holds only the 12 clips of its half, 14 persons, one day, never person `k`; the target has 24 clips.
3. Changing the target labels changes no guess.
4. Made-up guesses that are right only on the network's own clips give shared 100 and new 0.
5. In every pairing, each clip was in the source of exactly one of the two networks.

## 7. Limits

- **Lower scores than the seen runs are expected** (12 source clips instead of 24). Read the differences E and D, not the levels, and do not subtract E from the 15.4 points as if they were on one scale.
- **Clip and position in the session are tied**, since the clips were shown in the same order. The halves interleave, so a new clip still has neighbours in time in the source; this can only make E smaller, not larger.
- **"Without alignment" is not "without adaptation":** batch normalisation still sees the unlabelled target. Write "alignment loss off".
- The target holds all 24 clips without labels, as in transductive UDA, so half of them have no counterpart in the source.
- One method, one data set. "UDA methods" in general needs at least one more baseline (CSMM).

## 8. Closest work

Only the abstracts have been read so far.

- `chen2026-beyond`: two matched models trained on swapped clip sets, scored on the same trials; an exposure advantage on FACED that grows under contrastive alignment between persons. **The swap design is theirs and must be cited.**
- `xu2026-how`: published contrastive encoders lose 2 to 44 points once the test clips are new.

Different here: unsupervised domain adaptation that uses the unlabelled target person, EEG with eye movements, and alignment switched on and off with all else equal.
