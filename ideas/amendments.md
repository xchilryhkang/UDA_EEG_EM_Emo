# Amendments to the frozen protocol

Dated changes to `code/protocols/protocol_v2.md` (the plan in force; `ideas/plan_final.md` does not exist yet). Each entry is written before any result it affects is scored.

## 2026-12-26: learning rate of our networks 1e-3 -> 1e-4 (user)

- **Changes:** protocol v2 section 7, "Train, không dò": `lr 1e-3` becomes `lr 1e-4` for our networks (EEG and EM encoders, fusion, classifier) from now on. Everything else in section 7 stays: AdamW, weight decay 1e-2, batch 256, 100 epochs, validation after every epoch, no lr decay.
- **Epoch choice unchanged:** highest validation macro-F1 (section 4). Choosing by validation loss was compared and not adopted.
- **Reference config:** `code/configs/eeg1_mlp_em_lr1e-4.yaml`. `eeg1_mlp_em.yaml` (lr 1e-3) stays as the earlier run.
- **Why:** the user asked for the learning rate with the smoothest and most stable training. Measured on validation only (version A, 135 runs per lr, per-run curves, epochs 11-100):

| lr | mean change of val macro-F1 between epochs | best epoch above its own plateau | plateau val macro-F1 | sd over 3 seeds |
|---|---|---|---|---|
| 1e-3 | 2.69 | 7.22 | 60.35 | 1.96 |
| 3e-4 | 1.88 | 5.75 | 60.63 | 2.38 |
| 1e-4 | **1.11** | **4.30** | **60.66** | 2.54 |

  1e-4 has the smoothest curve, the smallest optimism of the best epoch, and the same plateau. The spread over seeds is slightly larger.
- **Test scores:** not opened for lr 3e-4 or 1e-4 when this was decided. The test of lr 1e-3 had been opened earlier (A and B of `sample1.md`).
- **Later:** the learning rate may be tuned again (user); protocol v2 section 4 allows at most 3 values per hyperparameter, chosen on validation.
- **Consequence:** results at lr 1e-3, including the `sample1.md` comparison (B - A), do not carry over to lr 1e-4.
