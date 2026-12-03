# Details

The longer notes. The short version is in the main `README.md`.

Numbers are mIoU in %, written as 1 click / 3 clicks / 5 clicks / box.

## Results in full

- **Stock model in PyTorch:** 57.9 / 75.9 / 79.6 / 80.0 on the val split (500 photos, 3,241 objects).
- **16-bit Core ML matches it, but only on CPU + GPU:** 58.1 / 75.8 / 79.9 / 80.0. So that is our
  baseline. On CPU only, 1 click drops to 47.9, and with "All" to 5.7.
  The story is in `results/coreml_diagnosis/README.md`.
- **8-bit weights:** the encoder goes from 58.7 to 40.2 MB at the same accuracy, as long as 10
  sensitive layers stay 16-bit. See `results/quant_sensitivity/README.md`.
- **Pruned encoder** (stage 4 50%, stage 3 25%, neck 25%, no retraining): 39 MB, or 26 MB with
  8-bit weights. Box and 3 or 5 clicks stay within about 1 point. 1 click loses 3.2, which misses
  our 1-point goal. See `results/pruned_coreml/README.md`. The pruning code for this model and its
  notes are on the `sensitivity-scan` branch for now.
- What each pruning fix wins back, as a graph: `results/pruning_fixes.png`, drawn by
  `python scripts/plot_pruning_fixes.py`.
- **Speed on an iPhone 17 Pro Max:** the encoder takes 17.7 ms, or 15.1 ms pruned + 8-bit. The stock
  decoder takes 93 ms because it runs on the CPU. Exported for a fixed number of points it runs on
  the GPU in 3.3 ms. See `results/iphone_timing/summary.csv`.
- **Timing app on an iPhone 17 Pro:** encoder 22.4 ms, first mask 104 to 114 ms with the stock
  decoder. 8-bit is no faster than 16-bit. See `results/iphone/README.md`.
- **Demo app:** tap an object, then edit it, all on the phone. See `ios/TEAM/README.md`.

Not done yet:

- Retraining to win back the 1-click accuracy.
- Accuracy scored on the phone itself, and on the held-out test split.
- Timing each encoder part on the phone.

## Setup notes

- Use **torch 2.7** for export. coremltools 9 fails to convert the encoder with newer torch.
- Make the venv with Python 3.11, 3.12 or 3.13. On 3.14, pip can't find torch 2.7.0.
  On a Mac: `brew install python@3.12`, then `python3.12 -m venv .venv`.
- The model code we build on is pinned in `third_party/efficientvit`.

## What is in the repo

- `team_sam/`: the Python library. Model loading, COCO splits, click simulation, pruning,
  evaluation (`evaluate.py`) and the Core ML backend for the Mac (`coreml_backend.py`).
- `export/`: `export_coreml.py` turns the model into Core ML files. `quantize_coreml.py` gives any
  exported encoder 8-bit weights.
- `scripts/`: set-up, scans and summaries. Each file starts by saying what it does and how to run it.
- `ios/TEAMBench/`: the timing app. `ios/TEAM/`: the demo app.
- `splits/`: frozen train / val / test image ids. Do not regenerate them once results exist.
- `results/`: scores per object, and summaries. Most folders have their own README.

## 1. Export to Core ML (about 1 min on a CPU)

```bash
python export/export_coreml.py --out coreml --per-stage
```

- Writes `coreml/L0_encoder_fp16.mlpackage` (59 MB), `L0_decoder_fp16.mlpackage` (12 MB), and one
  file per part: `L0_stage{0..4}_fp16.mlpackage` and `L0_neck_fp16.mlpackage`. Stage 4 alone holds
  45 MB of the 59.
- Core ML has no bicubic resize. The neck's two bicubic upsamples (32->64, 16->64) are replaced by
  matmuls with interpolation matrices taken from PyTorch itself. The largest difference from torch
  bicubic is printed at export (8e-7 on random input, float rounding only).
- ImageNet normalization is inside the encoder. The app pads with RGB(124,116,104), which
  normalizes to about 0. Checked against the PyTorch pipeline: input max diff 0.008, embedding
  relative diff 0.2 to 0.4%.
- The decoder is rewritten for batch size 1 without `repeat_interleave`, which Core ML cannot
  convert. It matches the PyTorch decoder exactly (max diff 0.0). It accepts 1 to 16 points. A box
  is two points with labels 2 and 3. With no box, append the point (0,0,-1).

## 2. 8-bit weights (any encoder)

```bash
python export/quantize_coreml.py coreml/L0_encoder_fp16.mlpackage   # -> coreml/L0_encoder_w8.mlpackage
python export/quantize_coreml.py coreml/*_encoder_fp16.mlpackage    # every exported encoder, stock or pruned
```

- The script only reads the Core ML model, so stock and pruned encoders get the same treatment:
  int8, linear symmetric, one scale per output channel, tensors under 2,048 values left FP16, no
  calibration data.
- Quantize only encoders. Pair every one with the stock `L0_decoder_fp16`.
- It prints the size on disk and the bits per weight, and adds a row to `results/quantization.jsonl`.
- **Which layers stay FP16:** by default the 1x1 output conv of every block in stages 3 and 4
  (`--keep-fp16 proj3 proj4`, 10 of 69 convs). Quantizing those is what breaks 8-bit. Each is
  followed by a BatchNorm with a large gain (median mostly 14-83x, against about 2x for similar
  layers that quantize fine), so its 8-bit error enters the main signal path at a large size.
  It happens with FP32 compute too, so it is separate from the FP16 issue.
- Other choices: `--keep-fp16 none` (everything 8-bit, file `*_w8-all`), or any of
  `stage0..stage4`, `neck`, `proj3`, `proj4`.

Stock L0 on a Mac, CPU + GPU, first 100 val photos (623 objects):

- FP16 Core ML, the baseline (58.7 MB): 60.0 / 76.1 / 81.3 / 80.9
- 8-bit everywhere (29.7 MB): 43.2 / 66.8 / 74.7 / 74.2
- **8-bit with proj3 + proj4 kept FP16, the default (40.2 MB): 60.4 / 76.2 / 81.0 / 80.9**
- The other variants, and the layer-by-layer scan, are in `results/quant_sensitivity/README.md`.

## 3. Check accuracy on a Mac

```bash
python -m team_sam.evaluate --split val --backend coreml \
  --encoder coreml/L0_encoder_fp16.mlpackage --decoder coreml/L0_decoder_fp16.mlpackage \
  --compute-units CPU_AND_GPU --out results/fp16_coreml_val_CPU_AND_GPU.jsonl
```

Compare with `results/fp32_torch_val.summary.json`. What we got on an M-series Mac, all 500 val photos:

- PyTorch FP32: 57.9 / 75.9 / 79.6 / 80.0
- **Core ML FP16, CPU + GPU (our baseline): 58.1 / 75.8 / 79.9 / 80.0**
- Core ML FP16, CPU only: 47.9 / 71.0 / 77.8 / 77.2
- Core ML FP16, All: 5.7 / 22.5 / 31.8 / 55.1

So run the FP16 encoder on CPU + GPU. On CPU only, or once the Neural Engine gets involved, it
loses accuracy in encoder stages 3 and 4. The decoder is fine either way.

- The FP32 and mixed FP16/FP32 rows, and what causes this, are in `results/coreml_diagnosis/README.md`.
- The same scores as a graph: `results/coreml_accuracy.png`, drawn by `python scripts/plot_coreml_accuracy.py`.
- Box score of the stock model by object size: small 76.6, medium 81.4, large 83.1.
- Scores per object are in `results/fp32_torch_val.jsonl`. The full PyTorch run takes about 25
  minutes on 4 CPU cores.

## 4. Time a model on an iPhone (Xcode, no code needed)

1. Open a `.mlpackage` in Xcode and go to **Performance**.
2. Click **+**, choose the connected iPhone and the compute units, and run the test.
3. Export the report into `results/iphone_timing/`.
4. Run `python scripts/summarize_iphone_timing.py`. It writes `summary.csv` and removes personal
   details (serial number, phone name) from the reports. Do this before you commit them.

- Keep the phone's screen on. With the screen off the same model runs about 10x slower.
- The first prediction after installing a model takes a few seconds. Later ones are fast.
- `python scripts/export_decoder_fixed.py --points 2 3 4 5 6` exports the decoders that run on the GPU.
- On the iPhone 17 Pro Max, Core ML keeps this model off the Neural Engine even with "All".
- Time to the first mask as a graph: `results/first_mask_time.png`, drawn by `python scripts/plot_first_mask_time.py`.
- The per-part files (`L0_stage*`, `L0_neck`) can be timed the same way. We have not done that.

## 5. Timing app on an iPhone (`ios/TEAMBench`)

1. In Xcode, create a new iOS App project named `TEAMBench` (SwiftUI, iOS 17+).
2. Delete the generated `ContentView.swift` and `TEAMBenchApp.swift`. Drag in everything in
   `ios/TEAMBench/`, including the `BenchImages` folder ("Copy items" + add to target).
3. Drag in `coreml/L0_encoder_fp16.mlpackage` and `coreml/L0_decoder_fp16.mlpackage`. Xcode
   compiles them to `.mlmodelc`.
4. Build in **Release** on the device, tap **Run benchmark**, then **Share CSV**.
5. Summarize with `python scripts/summarize_iphone_bench.py`.
6. For peak memory, use Instruments (Allocations / VM Tracker) on a fresh launch through the
   first mask.

- The default is 15 warm-ups and 30 trials over 20 photos per compute-unit setting. You can run
  all three settings or just one ("All only" = Neural Engine allowed).
- With **Accuracy check** on, each setting's encoder output and mask are first compared with
  CPU + GPU, the setting that matches PyTorch on the Mac. About 1.000 means the same output.
- The CSV header records the device, iOS version, thermal state and settings.
- Pick the setting with the lowest **p95 first_mask**, but only out of the ones that pass the
  accuracy check in step 3. Fast with wrong masks doesn't count.

## 6. Demo app (`ios/TEAM`)

- Build steps are in `ios/TEAM/README.md`.
- A tap and a box both reach the decoder as 2 points, so one small decoder file is enough.
  More taps per object would need the 3 to 6 point decoders and a small change in `SAMPipeline`.
- Models load with CPU + GPU, the setting whose masks match PyTorch.
- If signing complains about iCloud or Push Notifications, remove those two capabilities.
  The app does not use them.
- The tests in `ios/TEAMTests` have not been run yet. To try them, put the two files in a unit
  test target and press Cmd-U with the iPhone chosen.

## Evaluation protocol (frozen)

- Splits: 2,000 train2017 photos, 500 val and 1,000 test (both from val2017, no overlap), in
  `splits/splits.json`.
- Objects: non-crowd, mask of at least 100 px in the original photo.
- Click 1: the point inside the true mask farthest from its boundary (the photo's border counts
  as boundary). The decoder returns several masks and we keep the one with the highest predicted IoU.
- Clicks 2+: the deepest point of the largest error region (positive if the object was missed
  there, negative if the mask spilled over). All clicks so far are passed, with a single mask
  out. If no errors remain, the mask is kept.
- Box: the true box, single mask out. Reported overall and by COCO size (small < 32², medium < 96²).
- A row per object is saved, so paired bootstrap intervals over photos can be computed later.
