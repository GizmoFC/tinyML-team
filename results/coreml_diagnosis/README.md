# Core ML accuracy check and FP16 diagnosis (Nov 30)

Run on an Apple-silicon Mac with `scripts/overnight_queue.py` (plans `night` and `followup`).
Accuracy is mIoU (%) for 1 / 3 / 5 clicks and box prompts on the first 100 val photos (623 objects)
unless noted. PyTorch FP32 scores 60.2 / 76.3 / 80.7 / 81.0 on those photos.

## Result

- The conversion is correct: the FP32 Core ML model matches PyTorch.
- The FP16 decoder is fine. The FP16 **encoder** is only accurate on the GPU.
- The damage is in stages 3 and 4 on the CPU and the Neural Engine. The neck also fails on the
  Neural Engine.
- **Baseline: the stock FP16 export, run with compute units CPU + GPU.**

## Accuracy

| Encoder | Decoder | Compute units | 1 click | 3 clicks | 5 clicks | Box |
|---|---|---|---|---|---|---|
| FP32 | FP32 | ALL | 60.3 | 76.3 | 80.7 | 81.0 |
| FP32 | FP32 | CPU_ONLY | 60.3 | 76.3 | 80.7 | 81.0 |
| FP32 | FP16 | ALL | 60.2 | 76.4 | 80.7 | 81.0 |
| FP16 | FP16 | CPU_AND_GPU | 60.0 | 76.1 | 81.3 | 80.9 |
| FP16 | FP16 | CPU_ONLY | 49.3 | 72.4 | 79.6 | 78.0 |
| FP16 | FP16 | ALL | 5.8 | 22.9 | 32.4 | 55.0 |
| FP16 | FP32 | ALL | 5.8 | 23.0 | 32.7 | 55.0 |

FP16 on CPU + GPU against PyTorch on the same objects: -0.2 / -0.2 / +0.6 / -0.1 points.

### All 500 val photos (3,241 objects), Dec 1

PyTorch FP32 scores 57.9 / 75.9 / 79.6 / 80.0. The change is against PyTorch on the same objects,
with a 95% interval from resampling photos. Files: `results/*_coreml_val_*.jsonl`.

| Encoder | Compute units | 1 click | 3 clicks | 5 clicks | Box | Change in 1 click |
|---|---|---|---|---|---|---|
| FP32 | CPU_AND_GPU | 58.0 | 75.9 | 79.6 | 80.0 | +0.0 (-0.0 to +0.1) |
| FP16 (baseline) | CPU_AND_GPU | 58.1 | 75.8 | 79.9 | 80.0 | +0.1 (-0.1 to +0.4) |
| FP16 | CPU_ONLY | 47.9 | 71.0 | 77.8 | 77.2 | -10.1 (-11.2 to -8.9) |
| FP16 | ALL | 5.7 | 22.5 | 31.8 | 55.1 | -52.3 (-53.7 to -50.8) |
| FP16 with FP32 output convs in stages 3-4 | CPU_ONLY | 58.0 | 75.8 | 79.6 | 80.0 | +0.1 (-0.1 to +0.4) |
| FP16 with FP32 output convs in stages 3-4 | CPU_AND_GPU | 58.1 | 75.8 | 79.7 | 80.0 | +0.1 (-0.0 to +0.3) |

The decoder is FP16 in every row except the first, where it is FP32.
Run with `python scripts/overnight_queue.py --plan fullval` (about 100 minutes).

## Where FP16 breaks

Each exported part was given PyTorch's exact input. The number is the cosine similarity between its
output and PyTorch's, averaged over 4 benchmark photos. Every FP32 file scores 1.0000 on every setting.

| FP16 part | CPU_ONLY | CPU_AND_GPU | CPU_AND_NE | ALL |
|---|---|---|---|---|
| stage0 | 0.9999 | 1.0000 | 1.0000 | 1.0000 |
| stage1 | 0.9999 | 1.0000 | 1.0000 | 1.0000 |
| stage2 | 0.9998 | 1.0000 | 0.9999 | 0.9999 |
| stage3 | 0.7370 | 0.9975 | 0.3532 | 0.3532 |
| stage4 | 0.7192 | 0.9990 | 0.9554 | 0.9600 |
| neck | 0.9989 | 1.0000 | 0.1479 | 0.9999 |
| encoder | 0.8803 | 0.9996 | 0.2169 | 0.2183 |
| decoder | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

It is not overflow: the largest value PyTorch produces in the encoder is 1,604 (last attention block),
and FP16 holds up to 65,504 (`ranges.csv`). In stage 3 the BatchNorm after each block's 1x1 output
conv receives values with a standard deviation of 0.003 to 0.01 and scales them by up to 320. A likely
cause, not proven, is rounding inside those sums being amplified by that scale.

## Mixed FP16/FP32 encoders

Cosine similarity of the image embedding with PyTorch's, and accuracy with compute units ALL on the
first 50 val photos (301 objects; PyTorch 60.0 / 74.6 / 80.2 / 81.4).

| Kept in FP32 | Size (MB) | CPU_ONLY | CPU_AND_GPU | CPU_AND_NE | ALL | mIoU with ALL |
|---|---|---|---|---|---|---|
| nothing (stock FP16) | 59 | 0.8803 | 0.9996 | 0.2169 | 0.2183 | broken |
| stage3 | 64 | 0.9406 | 0.9998 | 0.1552 | 0.1527 | 19.3 / 36.6 / 42.3 / 40.0 |
| stage4 | 103 | 0.9665 | 0.9998 | 0.2157 | 0.2323 | 11.2 / 28.6 / 37.2 / 59.6 |
| 1x1 output convs of stages 3 and 4 | 80 | 0.9982 | 0.9999 | 0.2192 | 0.9992 | 59.9 / 75.0 / 81.2 / 81.3 |
| stages 3 and 4 | 108 | 0.9988 | 1.0000 | 0.7061 | 0.9998 | 60.1 / 74.5 / 80.5 / 81.3 |
| stages 3 and 4 + neck upsample layers | 108 | 0.9988 | 1.0000 | 0.9998 | 0.9998 | 60.1 / 74.5 / 80.4 / 81.3 |
| stages 3 and 4 + neck | 114 | 0.9999 | 1.0000 | 0.9999 | 0.9999 | 60.0 / 74.4 / 80.4 / 81.3 |
| everything (stock FP32) | 117 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | matches PyTorch |

Both stages have to be handled. On the CPU the 1x1 output convs are enough. The Neural Engine needs
all of stages 3 and 4 plus the neck's upsample layers in FP32, and it cannot run FP32, so those parts
move to another chip. The 80 MB model working under ALL depends on how this Mac scheduled it.

## Pruning check

`prune_exact.csv`: for every part, the pruned model and a model with the same channels masked give
the same embedding (largest relative difference 1.3e-5), so `team_sam/prune.py` cuts exactly what it
ranks. The scan in `results/sensitivity/` shows that without retraining, stages 3, 4 and the neck lose
about 50 points of one-click mIoU at every cut size from 12.5% up.

## Files

- `iou_<encoder>_<decoder>_<units>.summary.json`: the accuracy runs above.
- `iou_variant_<name>_ALL.summary.json`: accuracy of each mixed encoder (FP32 decoder for the two
  `fp16_safe_attention` runs, FP16 decoder for the rest).
- `parts_<units>.csv`, `variants.csv`, `ranges.csv`, `prune_exact.csv`: the tables above, with timings
  on the Mac (`predict_ms_median`, measured from Python, so a rough stand-in only).

## Reproduce

```bash
python export/export_coreml.py --out coreml --per-stage
python scripts/overnight_queue.py                 # about 90 minutes
python scripts/overnight_queue.py --plan followup # about 15 minutes
```
