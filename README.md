# TEAM: Tap and Edit Anything Model

Compressing the EfficientViT-SAM-L0 image encoder (structured pruning + 8-bit weights) for
interactive photo editing on iPhone. This repo holds the evaluation, export and on-device
benchmark code. The upstream model code is pinned as a submodule in `third_party/efficientvit`.

```
team_sam/          Python library: model loading, COCO splits, click simulation, evaluation
  evaluate.py      1/3/5-click + box-prompt mIoU on the frozen splits (torch or Core ML backend)
  coreml_backend.py  Core ML backend (macOS only), mirrors the iPhone preprocessing
export/
  export_coreml.py stock L0 -> Core ML (encoder, decoder, optional per-stage sub-models)
  quantize_coreml.py  any exported encoder -> 8-bit per-channel weights (sensitive layers kept FP16)
ios/TEAMBench/     Swift sources for the on-device latency benchmark app
scripts/           setup_assets.sh, make_splits.py, make_bench_images.py
splits/            frozen train/val/test image ids (DO NOT regenerate after results exist)
results/           per-instance JSONL + summaries
```

## Setup (Mac or Linux)

```bash
git clone --recurse-submodules https://github.com/GizmoFC/tinyML-team && cd tinyML-team
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
scripts/setup_assets.sh            # L0 weights + COCO val2017 (~1 GB). Add --train for the 2,000 train images
```

Use **torch 2.7** for export: coremltools 9 fails to convert the encoder with newer torch.

Heads up: make the venv with Python 3.11, 3.12 or 3.13. On 3.14, pip can't find torch 2.7.0.
On a Mac: `brew install python@3.12`, then `python3.12 -m venv .venv`.

## Phase 0 status

| Step | Where | Status |
|---|---|---|
| Frozen splits: 2,000 train2017 / 500 val / 1,000 test (val2017, disjoint) | any | done: `splits/splits.json` |
| Eval script: 1/3/5-click + box IoU by object size | any | done: `team_sam/evaluate.py` |
| FP32 PyTorch reference on val | any | done: 1-click **57.9**, 3-click 75.9, 5-click 79.6, box 80.0 mIoU (3,241 instances) |
| FP16 Core ML export (encoder, decoder, per-stage) | any | done: `export/export_coreml.py` |
| FP16 Core ML IoU on val (desktop check) | **Mac** | done: fine on CPU + GPU (1-click 58.1 vs 57.9 in PyTorch), bad on CPU only (47.9) and ALL (5.7). See step 2 |
| Compute-unit sweep + op placement | **Mac + iPhone** | todo |
| Per-block-group timing to choose 2 groups to prune | **Mac + iPhone** | todo |
| First-mask / repeat-prompt p50/p95 on iPhone | **Mac + iPhone** | todo |
| 8-bit weight-only encoder (stock and any pruned variant) | any | done: `export/quantize_coreml.py`, within 0.4 points of FP16 on val (Mac) |

### 1. Export (about 1 min on CPU)

```bash
python export/export_coreml.py --out coreml --per-stage
```

This writes `coreml/L0_encoder_fp16.mlpackage` (59 MB), `L0_decoder_fp16.mlpackage` (12 MB) and
`L0_stage{0..4}_fp16.mlpackage` + `L0_neck_fp16.mlpackage`.

Export notes:
- Core ML has no bicubic resize, so the neck's bicubic upsamples (32->64, 16->64) are
  replaced by matmuls with interpolation matrices taken from PyTorch itself. The max
  difference from torch bicubic is printed at export (8e-7 on random input, float rounding only).
- ImageNet normalization is inside the encoder. The app pads with RGB(124,116,104), which
  normalizes to about 0. Checked against the PyTorch pipeline: input max diff 0.008, embedding
  relative diff 0.2–0.4%.
- The decoder is rewritten for batch size 1 without `repeat_interleave`, which Core ML cannot
  convert. It matches the PyTorch decoder exactly (max diff 0.0). It accepts 1–16 points; the
  box is points with labels 2/3; append (0,0,-1) when there is no box.

### 1b. 8-bit weight quantization (any encoder)

```bash
python export/quantize_coreml.py coreml/L0_encoder_fp16.mlpackage   # -> coreml/L0_encoder_w8.mlpackage
python export/quantize_coreml.py coreml/*_encoder_fp16.mlpackage    # every exported encoder, stock or pruned
```

The script only reads the Core ML model, so stock and pruned encoders get exactly the same treatment:
int8, linear symmetric, one scale per output channel, tensors under 2,048 values left FP16, no
calibration data. Quantize only encoders (pair every variant with the stock `L0_decoder_fp16`). It prints
size on disk and effective bits per weight and appends a row to `results/quantization.jsonl`.

**Which layers stay FP16.** By default the 1x1 output conv of every block in stages 3 and 4 stays FP16
(`--keep-fp16 proj3 proj4`, 10 of 69 convs). Quantizing those layers is what breaks 8-bit. A one-layer-
at-a-time scan of all 69 convs (`results/quant_sensitivity/`) finds these 10, and only these, move the
encoder output noticeably. Each is followed by a BatchNorm with a large gain (median mostly 14-83x, vs ~2x for
similar layers that quantize fine), so its 8-bit error enters the main signal path at a large size. It
happens with FP32 compute too, so it is separate from the FP16 issue. Other choices:
`--keep-fp16 none` (everything 8-bit, file `*_w8-all`), or any of `stage0..stage4`, `neck`, `proj3`, `proj4`.

Stock L0, Mac, CPU_AND_GPU, first 100 val images (623 objects), mIoU %:

| Encoder | Size | Bits/weight | 1 click | 3 clicks | 5 clicks | Box |
|---|---|---|---|---|---|---|
| FP32 PyTorch | — | 32 | 60.2 | 76.3 | 80.7 | 81.0 |
| FP16 Core ML (baseline) | 58.7 MB | 16.00 | 60.0 | 76.1 | 81.3 | 80.9 |
| 8-bit, everything (`--keep-fp16 none`) | 29.7 MB | 8.07 | 43.2 | 66.8 | 74.7 | 74.2 |
| **8-bit, proj3 + proj4 kept FP16 (default)** | **40.2 MB** | **10.93** | **60.4** | **76.2** | **81.0** | **80.9** |
| 8-bit, stages 3 and 4 kept FP16 | 54.3 MB | 14.79 | 60.4 | 76.3 | 80.9 | 80.9 |

Keeping only the 7 most sensitive of those 10 (stage 3 blocks 1-4, stage 4 blocks 1-3) also held up
(35.2 MB, 60.1 / 76.1 / 81.3 / 81.1). It was picked from 3 photos; the 20-image scan ranks the same 7
on top, but it is not the default until checked on more images.
Pruned encoders keep the same layer positions; `stage4:0.5` goes from 42.0 to 27.3 MB.

### 2. Desktop Core ML IoU check (Mac)

```bash
python -m team_sam.evaluate --split val --backend coreml \
  --encoder coreml/L0_encoder_fp16.mlpackage --decoder coreml/L0_decoder_fp16.mlpackage \
  --compute-units CPU_AND_GPU --out results/fp16_coreml_val_CPU_AND_GPU.jsonl
```

Compare with `results/fp32_torch_val.summary.json`. Report the mean IoU change.

What we got on an M-series Mac, all 500 val photos (mIoU %):

| Encoder | Compute units | 1 click | 3 clicks | 5 clicks | Box |
|---|---|---|---|---|---|
| PyTorch FP32 | | 57.9 | 75.9 | 79.6 | 80.0 |
| Core ML FP32 | CPU_AND_GPU | 58.0 | 75.9 | 79.6 | 80.0 |
| Core ML FP16 (our baseline) | CPU_AND_GPU | 58.1 | 75.8 | 79.9 | 80.0 |
| Core ML FP16 | CPU_ONLY | 47.9 | 71.0 | 77.8 | 77.2 |
| Core ML FP16 | ALL | 5.7 | 22.5 | 31.8 | 55.1 |
| FP16, but FP32 output convs in stages 3-4 (80 MB) | CPU_ONLY | 58.0 | 75.8 | 79.6 | 80.0 |

So run the FP16 encoder on CPU + GPU. On CPU only, or once the Neural Engine gets involved, it loses
accuracy in encoder stages 3 and 4. The decoder is fine either way. We haven't tried any of this on
an iPhone yet. The longer story is in `results/coreml_diagnosis/README.md`.

### 3. Compute units + per-block timing (Mac + iPhone, no code needed)

Open each `.mlpackage` in Xcode, go to **Performance**, click **+**, choose the connected
iPhone, and run it once per compute unit (CPU only / CPU+GPU / All). Record the median
prediction time and load time, and note which ops fall back to CPU in the op-placement view.
Do this for `L0_encoder_fp16`, `L0_decoder_fp16` and each `L0_stage*` / `L0_neck` sub-model.
The two slowest stage groups are the pruning targets. Size hint: stage4 alone holds 45 MB of
the 59 MB encoder.

### 4. First-mask latency on iPhone (Xcode app)

1. In Xcode, create a new iOS App project named `TEAMBench` (SwiftUI, iOS 17+).
2. Delete the generated `ContentView.swift` and `TEAMBenchApp.swift`, then drag in everything in
   `ios/TEAMBench/`, including the `BenchImages` folder ("Copy items" + add to target).
3. Drag in `coreml/L0_encoder_fp16.mlpackage` and `coreml/L0_decoder_fp16.mlpackage`. Xcode
   compiles them to `.mlmodelc`.
4. Build in **Release** on the device, tap **Run benchmark**, then **Share CSV**. The default is
   15 warm-ups and 30 trials over 20 images per compute-unit setting. You can run all three
   compute-unit settings or just one ("All only" = Neural Engine allowed). With **Accuracy check** on,
   each setting's encoder output and mask are first compared with CPU+GPU (the setting that matches
   PyTorch on the Mac); about 1.000 means the same output. The CSV header records the device, iOS
   version, thermal state and settings. Summarize with `python scripts/summarize_iphone_bench.py`.
5. For peak memory, use Instruments (Allocations / VM Tracker) on a fresh launch through the
   first mask.

Pick the compute-unit setting with the lowest **p95 first_mask** for all later comparisons, but only
out of the ones that pass the accuracy check in step 2. Fast with wrong masks doesn't count.

## Results so far

Stock L0, FP32 PyTorch (CPU), val split (500 images, 3,241 instances), mIoU %:

| 1 click | 3 clicks | 5 clicks | box | box small | box medium | box large |
|---|---|---|---|---|---|---|
| 57.9 | 75.9 | 79.6 | 80.0 | 76.6 | 81.4 | 83.1 |

Per-instance rows: `results/fp32_torch_val.jsonl`. The full run takes about 25 minutes on 4 CPU cores.

## Evaluation protocol (frozen)

- Instances: non-crowd, mask ≥ 100 px in the original image.
- Click 1: the point inside the GT farthest from its boundary (image border counts as
  boundary); multimask output, keep the mask with the highest predicted IoU.
- Clicks 2+: the deepest point of the largest error region (positive if missed foreground,
  negative if false positive); all clicks so far are passed; single-mask output; if no
  errors remain, the mask is kept.
- Box: the GT box, single-mask output; reported overall and by COCO size (small < 32², medium < 96²).
- Per-instance rows are saved so image-level paired bootstrap CIs can be computed later.
