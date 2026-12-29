# CSMM: differences from the original

| Item | Content |
|---|---|
| Source | zhu2025-multimodal (IEEE TAFFC 2025); https://github.com/xbrainnet/CSMM, commit `ea99eed` |
| Form | The cloned code was edited in place. The original repository has no licence |
| Kept | Layer sizes, weight initialisation, losses, gradient-reversal schedule, optimiser settings, source selection rule, momentum queue |

## Bugs fixed

1. **Source domains were not subjects.** All source windows were shuffled together before being cut into equal
   "domains", so source selection chose between random mixtures. Now one domain is one subject.
2. **Epoch chosen by target accuracy** in all three scripts. Now the epoch count is fixed and the last epoch is used.
3. **True pairs could be drawn as negatives** in the matching loss. They are now excluded.
4. **Clip numbers were assigned to the first source subject only**; every other window got number 0, which was also the
   initial value of the queue. Now numbers are right for everyone and the empty queue holds -1.
5. The EM encoder never received its weight initialisation (the EEG encoder received it twice).
6. Attention was scaled after the softmax. Now before, as in paper Eq. 16-17.
7. The attention mask call did not exist (`mask_fill`); its result was also dropped. The mask is not used by CSMM.
8. `iterator.next()`, hard-coded `cuda`, `torch.save(model)` / `torch.load` between epochs, missing data files.
9. A source batch with one window crashes batch normalisation. Such a batch is skipped.

## Changes required by the protocol

| Point | Original | Here |
|---|---|---|
| Clips | 19 of 24 | 24, with the fixed folds |
| Source subjects | 14 | 12; the 2 validation subjects are not used |
| Input normalisation | none in the code | z-score per person, section 4 |
| Alignment epochs | EEG 2, EM 2000 | 100 for both |
| Positive pairs | same clip number | same window; `--pairing clip` gives the ablation |
| Final prediction | L1-normalised log-probabilities, summed | mean of the three probability vectors |

## Not settled by the protocol: values chosen here (first two confirmed 2026-12-23)

| Point | Paper | Original code | Used |
|---|---|---|---|
| Normalisation of the aligned features before fusion | not stated | MinMax(-1, 1) fitted on source + target | z-score per person; target statistics from `TGT_UNL` only |
| Weight of the contrastive loss | 1 (Eq. 32) | 0.9 | 1 |
| Fusion batch size | not stated | 128 in the script, 256 in the config | 128 |
| Learning-rate schedule | not stated | cosine in the config, never applied | constant |
| Source selection pass | not stated | network in training mode | training mode |

## Properties of the method to keep in mind

- One window is one token, so the attention weight is always 1: the "attention" layers act as linear layers with
  normalisation, and the query and key weights receive no gradient. This is how the authors' code works.
- `alpha` in the original config has no effect in the original code, so it was removed.

## Speed changes (same mathematics)

Built-in scaled dot-product attention, one fusion pass for positive and negative pairs, grouped momentum update. Checked
against the unoptimised version with dropout off: largest difference after 8 training steps 4e-15.

## Not implemented

Source-only baseline, `adapt_gain`, and the clip probe (section 7.4). The trained weights are saved, so the CSMM part of
the probe needs no retraining.
