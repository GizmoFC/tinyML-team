# Pruning results so far (Nov 30, 2026)

All numbers: first 100 val images (623 objects), mIoU %. Unpruned: 1-click 60.2, 3-click 76.3, 5-click 80.7, box 81.0.
Encoder 58.6 MB (FP16), 34.8 GMACs. "Drop" = unpruned score minus pruned score, before any retraining.
Weight-rule scan (all parts, 25/50/75%): see `results/sensitivity/` (Issa's run on main matches ours exactly).

## 1. Activation-aware importance (`--importance activation`)
Channels scored by weight size x activation size (RMS on 16 photos) instead of weight size alone.

| part | cut | drop 1-click | drop 3-click | drop 5-click | drop box | size MB | MACs saved |
|---|---|---|---|---|---|---|---|
| stage3 | 25% | 52.1 | 50.9 | 46.8 | 24.5 | 57.2 | 2.7% |
| stage3 | 50% | 51.3 | 53.1 | 49.0 | 25.1 | 55.8 | 5.5% |
| stage4 | 25% | 50.3 | 50.5 | 44.9 | 22.9 | 50.3 | 4.1% |
| stage4 | 50% | 51.6 | 48.2 | 45.6 | 24.6 | 41.9 | 8.2% |
| **neck** | **25%** | **5.8** | **3.5** | **1.4** | **1.5** | 57.4 | **7.7%** |
| neck | 50% | 19.3 | 16.4 | 12.4 | 17.0 | 56.1 | 15.4% |

With the weight rule, neck 25% dropped 54.8 (1-click) / 33.3 (box). The activation rule fixes the neck. Stages 3-4 still collapse.

## 2. One block at a time, 25% cut, activation rule

| block | drop 1-click | drop 3-click | drop 5-click | drop box | size MB | MACs saved |
|---|---|---|---|---|---|---|
| stage3.0 | 23.1 | 15.0 | 11.0 | 7.5 | 58.2 | 1.2% |
| stage3.1 | 51.5 | 53.7 | 49.0 | 25.3 | 58.4 | 0.4% |
| stage3.2 | 53.9 | 50.1 | 47.0 | 25.2 | 58.4 | 0.4% |
| stage3.3 | 16.1 | 10.1 | 7.5 | 5.0 | 58.4 | 0.4% |
| stage3.4 | 53.8 | 55.3 | 51.1 | 24.8 | 58.4 | 0.4% |
| **stage4.0** | **9.1** | **1.2** | **0.2** | **1.1** | 56.3 | 1.7% |
| stage4.1 | 48.2 | 43.9 | 39.8 | 23.0 | 57.1 | 0.6% |
| stage4.2 | 31.6 | 22.7 | 18.3 | 23.5 | 57.1 | 0.6% |
| stage4.3 | 29.4 | 18.7 | 13.8 | 5.6 | 57.1 | 0.6% |
| **stage4.4** | **4.0** | **2.3** | **1.7** | **2.6** | 57.1 | 0.6% |

Whole stages collapse because each contains at least one fragile block (3.1, 3.2, 3.4, 4.1). stage4.0 (the largest block) and stage4.4 are safe.

## 3. Retraining (distillation), 5 epochs, lr 1e-4, whole encoder trained, BatchNorm frozen

| cut | rule | before: 1-click / box | after: 1-click / 3-click / 5-click / box | copying error before -> after |
|---|---|---|---|---|
| stage4 25% | weight | 7.2 / 55.5 | 9.7 / 28.5 / 41.0 / 54.7 | 0.0196 -> 0.0042 |
| neck 50% | activation | 42.0 / 65.4 | 18.9 / 39.0 / 50.7 / 57.4 | 0.0062 -> 0.0036 |

Retraining lowers the copying error (embedding MSE) but does not recover accuracy, and for the neck it makes it worse.
The training setup, not the cut, is the problem.

## Best result so far
**neck 25%, activation rule, no retraining:** 7.7% fewer MACs, -5.8 1-click, -1.5 box.

## Next
1. Retraining changes: lower learning rate (1e-5), train only the cut blocks, and recompute BatchNorm stats after
   the cut (`--bn-recal`, Issa's suggestion: BatchNorm in stages 3-4 scales by up to ~320x). Test on neck 50%.
2. Combine the safe parts: neck + stage4.0 + stage4.4.
3. iPhone timing per stage, to check that fewer MACs means faster on the phone.
