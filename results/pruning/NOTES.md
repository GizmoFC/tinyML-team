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

## 4. Bias correction works (Dec 2, Colab CPU, first 30 val images, 1-click / box drop)

Activation rule + `--bias-correct`, no retraining. Unpruned on these 30 images: 57.7 / 76.0 / 79.4 / 81.6.
Results in `results/quick_cpu/`. With 30 images, differences under ~1 point are noise.

| cut | before (100 images, table 1-2) | with bias correction | size MB | MACs saved |
|---|---|---|---|---|
| stage3.1 25% | 51.5 / 25.3 | **0.5 / 0.1** | 58.4 | 0.4% |
| stage3.2 25% | 53.9 / 25.2 | **0.3 / 0.2** | 58.4 | 0.4% |
| stage3.4 25% | 53.8 / 24.8 | **-0.2 / -0.1** | 58.4 | 0.4% |
| stage4.1 25% | 48.2 / 23.0 | **-0.1 / 0.1** | 57.1 | 0.6% |
| stage3 25% | 52.1 / 24.5 | 9.1 / 2.0 | 57.2 | 2.7% |
| stage3 50% | 51.3 / 25.1 | 15.1 / 8.0 | 55.8 | 5.5% |
| **stage4 25%** | 50.3 / 22.9 | **0.7 / 0.3** | **50.3** | 4.1% |
| stage4 50% | 51.6 / 24.6 | 10.6 / 1.6 | 41.9 | 8.2% |
| neck 25% | 5.8 / 1.5 | 3.4 / 1.0 | 57.4 | 7.7% |
| neck 50% | 19.3 / 17.0 | 16.7 / 3.2 | 56.1 | 15.4% |

- The ~50-point collapse in stages 3-4 was the missing average, not lost information: single fragile blocks now
  lose nothing.
- **stage4 25% meets the 1-point target with no retraining** (-14% weights).
- Cutting all 5 blocks of stage 3 still loses 9-15 points: each block's correction is measured on the uncut
  model, so the errors of earlier cut blocks pile up. The neck barely improves: its loss is real, not a shift.

## Next (Dec 2)

**Why a 25% cut of one block can cost 50 points.** Every cut block ends in a 1x1 conv (the reader) followed by
a BatchNorm, with no activation in between. The hidden channels come out of an activation function, so their
values are mostly positive and their average is not zero. Cutting channels removes their share of the reader's
sum, but the BatchNorm still subtracts a stored average that includes it. In stages 3-4 that BatchNorm multiplies
by up to ~320x, so the missing average becomes a large, constant error on the main signal path.

**Fix 1: bias correction (`--bias-correct`, no training).** Measure each hidden channel's average on 16 photos,
and lower the BatchNorm's stored average by exactly what the removed channels contributed on average. Tested on
random weights: the shift in the BatchNorm output average goes from 0.26-0.61 to ~1e-7, and ratio 0 changes nothing.
Real accuracy still to be measured.

**Fix 2: BatchNorm recalibration, output only (`--bn-recal 64 --bn-recal-scope output`).** Re-measures only the
BatchNorm after the reader. The old version re-measured every BatchNorm in the block, including ones whose input
the cut does not change.

**Fix 3: retraining defaults.** Now lr 1e-5 and only the cut blocks train (`--train-scope cut`). Use
`--train-scope encoder --lr 1e-4` for the old setup.

Runs, in order (Colab, ~2 min per scored model on 100 images):

```bash
# A. Per-block, 25%, activation rule + bias correction (~25 min). Compare with table 2 above.
python scripts/sensitivity_scan.py --importance activation --bias-correct --ratios 0.25 \
  --groups stage3.0 stage3.1 stage3.2 stage3.3 stage3.4 stage4.0 stage4.1 stage4.2 stage4.3 stage4.4
# B. Whole parts with bias correction (~20 min). Compare with table 1 and results/sensitivity/.
python scripts/sensitivity_scan.py --importance activation --bias-correct --groups stage3 stage4 neck --ratios 0.125 0.25 0.5
# C. Same as A, plus output-only BatchNorm recalibration (~25 min). Only if A still shows big drops.
python scripts/sensitivity_scan.py --importance activation --bias-correct --bn-recal 64 --bn-recal-scope output \
  --ratios 0.25 --groups stage3.1 stage3.2 stage3.4 stage4.1
# D. Best combination from A-B, then short retraining of the cut blocks only.
python scripts/finetune_pruned.py --prune neck:0.25 stage4.0:0.5 stage4.4:0.5 --importance activation --bias-correct --epochs 3
```

Target from the proposal: at most a 1 point mIoU drop. Then: iPhone timing per stage, to check that fewer MACs
means faster on the phone.
