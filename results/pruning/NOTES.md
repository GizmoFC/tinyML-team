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

## 5. Least-squares reconstruction (Dec 2, Colab CPU, same 30 images, drop 1 / 3 / 5-click / box)

`--reconstruct` (64 calibration photos), activation rule, no retraining. Results in `results/quick_cpu_recon/`.

| cut | bias correction only | **reconstruction** | size MB | MACs saved |
|---|---|---|---|---|
| stage3 25% | 9.1 / 4.1 / 0.3 / 2.0 | **0.4 / -0.8 / -0.9 / 0.2** | 57.2 | 2.7% |
| stage3 50% | 15.1 / 8.6 / 4.6 / 8.0 | 4.9 / 2.9 / 2.2 / 0.3 | 55.8 | 5.5% |
| stage4 25% | 0.7 / -2.4 / -1.6 / 0.3 | **0.8 / -0.8 / -0.3 / 0.6** | 50.3 | 4.1% |
| stage4 50% | 10.6 / 5.0 / 1.6 / 1.6 | **0.1 / -1.2 / -1.6 / 0.7** | **41.9** | 8.2% |
| neck 25% | 3.4 / 2.8 / 0.9 / 1.0 | 3.1 / 1.1 / -0.6 / 0.7 | 57.4 | 7.7% |
| neck 50% | 16.7 / 9.7 / 4.5 / 3.2 | 3.9 / 3.1 / 1.2 / 1.9 | 56.1 | 15.4% |

Sequential + reconstruction on stage 3 (`results/quick_cpu_recon_seq/`): 25% 0.7 / -0.2 / -1.2 / 0.2, 50% 5.0 / 1.0 / 1.0 / 0.3,
the same as reconstruction alone, so `--sequential` is not needed.

- **stage4 50% now meets the 1-point target with no retraining: -28.5% weights (58.6 -> 41.9 MB FP16).**
- The 10 reader convs that reconstruction changes in stages 3-4 are exactly the 10 layers `quantize_coreml.py` keeps
  FP16 (`proj3 proj4`), so 8-bit leaves them untouched. Aleezay measured stage4:0.5 + 8-bit at 27.3 MB (vs 58.7).
- MACs drop less than size: stage 4 runs at 16x16, so it holds most of the weights but little of the compute. Only
  the iPhone timing can say how much faster it is.

## 6. Final check on 100 images (Dec 2, Colab CPU)

`--reconstruct --importance activation --save`, no retraining, first 100 val images (623 objects). Unpruned: 60.2 / 76.3 /
80.7 / 81.0, identical to the earlier GPU runs, so CPU and GPU results compare directly. Models in `results/final_pruning/models/`.

| cut | drop 1-click | 3-click | 5-click | box | FP16 size | MACs saved |
|---|---|---|---|---|---|---|
| stage4 50% | 2.7 | -0.3 | -0.5 | 0.4 | 41.9 MB | 8.2% |
| stage4 50% + stage3 25% | 4.2 | 0.1 | -0.1 | 0.5 | 40.5 MB | 10.9% |
| **stage4 50% + stage3 25% + neck 25% (final)** | **3.4** | **0.6** | **0.0** | **0.8** | **39.3 MB** | **18.6%** |
| stage4 75% | 5.2 | 0.8 | 0.9 | 1.2 | 33.6 MB | 12.2% |

- **Final pruned model: stage4:0.5, stage3:0.25, neck:0.25.** 3-click, 5-click and box stay within 1 point, with
  -33% weights and -18.6% MACs. It is also the best of the three combos on 1-click.
- **1-click misses the 1-point target by ~2-3 points** in every combo. The 30-image runs were too few to show this.
  With one click the decoder picks one of 3 candidate masks (part vs whole object), and small changes to the
  embedding can flip that choice. Every extra click or a box removes the ambiguity, and those stay within 1 point.
  Recovering 1-click is the job for retraining (`finetune_pruned.py --reconstruct`, needs a GPU).
- Next: export (`export_coreml.py --pruned`), 8-bit, iPhone timing.

**Rebuild the final pruned model** (~10-15 min on an M-series Mac or Colab, after `scripts/setup_assets.sh`).
Keep `--limit 100`: the 64 calibration photos are the val photos right after the scored ones, so a different
limit gives slightly different weights.

```bash
python scripts/sensitivity_scan.py --limit 100 --importance activation --reconstruct --save \
  --combos stage4:0.5,stage3:0.25,neck:0.25 --out results/final_pruning
python export/export_coreml.py --pruned results/final_pruning/models/stage4-50_stage3-25_neck-25.pt --out coreml
python export/quantize_coreml.py coreml/L0_stage4-50_stage3-25_neck-25_encoder_fp16.mlpackage  # from branch quantize-w8
python export/export_coreml.py --skip-encoder --out coreml  # stock decoder, shared by every encoder
```

Outputs: `coreml/L0_stage4-50_stage3-25_neck-25_encoder_fp16.mlpackage` (~39 MB), `..._encoder_w8.mlpackage` (~26 MB,
tested on random weights), `L0_decoder_fp16.mlpackage`. Export and 8-bit also run on Linux (Colab), torch 2.7. On Colab, first run
`pip install torch==2.7.0 torchvision==0.22.0 "coremltools>=9.0" "numpy<2.3"`: with newer numpy, coremltools fails with
"only 0-dimensional arrays can be converted to Python scalars".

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

**Fix 4: sequential cutting (`--sequential`).** Cuts blocks one at a time in model order and measures each block
after the earlier cuts, so its correction also absorbs their error. For whole stages (the stage 3 pile-up).

**Fix 5: least-squares reconstruction (`--reconstruct`, no training).** Bias correction only gives back the removed
channels' average. Reconstruction refits the reader's weights on the kept channels so they also stand in for the
removed channels' photo-to-photo variation (closed form, seconds). Includes the bias correction. Uses 64 calibration
photos by default: with 16, stage 4 (3,072 channels, 16x16 pixels) overfits. On random weights with 64 photos it
matches bias correction on stage 4 and beats it on stage 3 and the neck (held-out photos).

New options: `--combos stage4:0.25,stage3:0.25` scores several cuts together in one run, and `--save` writes each cut
model to `<out>/models/<name>.pt`, which `export/export_coreml.py --pruned` converts for the iPhone.

Runs (Colab CPU works, ~1.5 min per scored model on 30 images, ~5 min on 100):

```bash
# E. Reconstruction on the parts that still lose points (~12 min)
python scripts/sensitivity_scan.py --limit 30 --importance activation --reconstruct \
  --groups stage3 stage4 neck --ratios 0.25 0.5 --out results/quick_cpu_recon
# F. Sequential + reconstruction on stage 3 (the pile-up) (~8 min)
python scripts/sensitivity_scan.py --limit 30 --importance activation --reconstruct --sequential \
  --groups stage3 --ratios 0.25 0.5 --out results/quick_cpu_recon_seq
# G. Final: the best combination from E-F, on 100 images, saved for export (~5 min per combo)
python scripts/sensitivity_scan.py --limit 100 --importance activation --reconstruct [--sequential] \
  --combos <best combos> --save --out results/final_pruning
```

Target from the proposal: at most a 1 point mIoU drop. Retraining (`finetune_pruned.py`, same new options) only if
G misses the target and a GPU is available. Then: export the saved model, 8-bit it, and time it on the iPhone.
