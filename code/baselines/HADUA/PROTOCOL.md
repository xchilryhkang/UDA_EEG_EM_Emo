# HADUA under protocol v3

Short form of `code/protocols/protocol_v3.md` for this baseline only. If the two disagree, protocol v3 counts.
It replaces the section "Protocol" of `DEVIATIONS.md` (one source day, arms U and S), which describes the runs before 2026-12-31.

## Setting

| Item | Value | In `run_seed4.py` |
|---|---|---|
| Source | 14 persons other than `k`, the two days other than `j`, 48 clips, labelled | done |
| Target | person `k`, day `j`, 24 clips, no labels; used to adapt, then scored | done |
| Runs | 15 `k` x 3 `j` x seeds 0-4 = **225** | done |
| Validation | none | done |
| Length | 200 epochs, last epoch scored; 1 epoch = 6 batches (set by the target), 1,200 steps | done |
| Input | EEG 310 + eye 31, 4 classes | done |
| Normalisation | log of eye columns 19, 21, 26, 29; z-score per (person, day), eye on windows with eye only; NaN -> 0 | done |
| Loss | CE + 1.0 x MMD + 0.1 x CMMD | done |
| Optimizer | Adam, batch 128, weight decay 1e-3, lr 5e-3 encoders, 5e-2 attention | done |
| Classifier | trained, lr 5e-3 as the encoders (the published code leaves it untrained; 5e-2 stops training, `DEVIATIONS.md`) | done |
| Main score | macro-F1 per clip: mean of the windows' log probabilities, 24 clips per run | done |
| Other scores | clip accuracy; window accuracy and macro-F1 | done |
| Saved | window predictions every 10 epochs, as logits (float16 probabilities can become 0, log = -inf) | done |
| Summary | mean over `j` and seeds per person, then mean +- SD over 15 persons | done |

## Extra tables, never in the main one

| Table | What changes | In `run_seed4.py` |
|---|---|---|
| Oracle | best epoch by target score, from the saved predictions; no new runs | done, in the summary |
| Target statistics | target z-scored with the mean statistics of the 14 source persons | **to do** |
| Seen clips | the original setup, within one day: source = 14 other persons on day `j`, target = person `k` on the same day; 15 x 3 = 45 runs, seed 0; analysis only | `--seen` |
| SEED-V | everything locked from SEED-IV, only input size and number of classes change; run once | **to do** |

## Checks before running

In `code/tests/test_hadua_v3.py` (17 s) and, for 1, in every run.

1. `k` and `j` are not in the source; source = 14 x 2 x 24 clips, target = 24 clips.
2. Shuffling the target labels changes neither weights nor predictions.
3. The main score is read from epoch 200.
4. Same key and seed give the same result.

## Open

- "Target statistics" is not written yet: are the statistics averaged over the 14 source persons on both source days?
