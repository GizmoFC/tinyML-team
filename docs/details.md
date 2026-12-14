# Details

The main README is the short version. This page has each step by itself.

## Where the results are

- `results/summary.txt`: every accuracy number in one table.
- `results/test`: the four encoders on the 1,000 test photos.
- `results/coreml_diagnosis`: why the 16-bit model only works on CPU + GPU.
- `results/quant_sensitivity`: 8-bit weights.
- `results/pruning` and `results/pruned_coreml`: the pruned encoder.
- `results/iphone_timing`: Xcode timing on an iPhone 17 Pro Max.
- `results/iphone_in_app`: timing inside an app, same phone.
- `results/iphone`: the timing app on an iPhone 17 Pro, Dec 2.

## Setup notes

- Python 3.11, 3.12 or 3.13. On 3.14, pip can't find torch 2.7.0.
  On a Mac: `brew install python@3.12`, then `python3.12 -m venv .venv`.
- Keep torch at 2.7. coremltools 9 fails to convert the encoder with newer torch.
- `scripts/setup_assets.sh --train` also downloads the 2,000 train photos. Only retraining needs them.

## 1. Make the Core ML files

```bash
python export/export_coreml.py --out coreml
```

- Writes the encoder (59 MB) and two decoders.
- `L0_decoder_fp16` takes 1 to 16 points. The Mac scoring uses it.
- `L0_decoder_fp16_fixed2` takes exactly 2 points. Use it on the iPhone, where it runs on the GPU.
  One tap is 2 points (the tap and a padding point). One box is 2 points (its corners).
- `--decoder-points 2 3 4 5 6` writes more sizes. `--per-stage` writes one file per encoder part.
- Core ML has no bicubic resize. We replace it with two matrix products. Difference from PyTorch: about 1e-6.
- A box is two points with labels 2 and 3. With no box, add the point (0, 0, -1).

## 2. 8-bit weights

```bash
python export/quantize_coreml.py coreml/L0_encoder_fp16.mlpackage
```

- Writes `L0_encoder_w8.mlpackage`: 40 MB instead of 59 MB.
- Ten layers stay 16-bit: the last layer of each block in stages 3 and 4. In 8 bits they break accuracy.
- It works on any encoder, stock or pruned.

## 3. Prune the encoder

```bash
python scripts/sensitivity_scan.py --limit 100 --importance activation --reconstruct --save \
  --combos stage4:0.5,stage3:0.25,neck:0.25 --out results/final_pruning
python export/export_coreml.py --pruned results/final_pruning/models/stage4-50_stage3-25_neck-25.pt --out coreml
```

- Cuts 50% of stage 4, 25% of stage 3 and 25% of the neck. No retraining.
- Keep `--limit 100`. Another number picks other calibration photos and gives slightly different weights.
- The notes are in `results/pruning/NOTES.md`.

## 4. Score on a Mac

```bash
python -m team_sam.evaluate --split val --backend coreml \
  --encoder coreml/L0_encoder_fp16.mlpackage --decoder coreml/L0_decoder_fp16.mlpackage \
  --compute-units CPU_AND_GPU --out results/fp16_coreml_val_CPU_AND_GPU.jsonl
```

- `--split test` scores the 1,000 held-out photos.
- Always use `CPU_AND_GPU`. On CPU only, or with all chips, the 16-bit encoder gives wrong masks.
- `python scripts/summarize_results.py` puts all the scores in `results/summary.txt`.

## 5. Time a model on an iPhone with Xcode

1. Open a `.mlpackage` in Xcode and go to Performance.
2. Click +, choose the iPhone and the compute units, and run the test.
3. Export the report into `results/iphone_timing/`.
4. Run `python scripts/summarize_iphone_timing.py`. It writes `summary.csv` and removes the serial
   number and the phone's name from the reports. Do this before you commit them.

- Keep the screen on. With the screen off the same model is about 10 times slower.
- The first prediction after installing takes a few seconds.

## 6. The timing app (`ios/TEAMBench`)

1. In Xcode, make a new iOS App called `TEAMBench` (SwiftUI).
2. Put in the four Swift files and the photos from `ios/TEAMBench/BenchImages`.
3. Put in the models you want to time. Type their names in the app.
4. Build in Release on the phone. Tap Run benchmark, then Share CSV.

- With Xcode 26 we first removed three build settings from the new project: Default Actor Isolation,
  Approachable Concurrency and Member Import Visibility. We did not try with them left on.
- The app can compare a chip setting with CPU + GPU on the phone (the Accuracy check switch).

## 7. The demo app (`ios/TEAM`)

Build steps are in `ios/TEAM/README.md`.

- A tap and a box are both 2 points, so the app only needs the 2-point decoder.
- Its tests in `ios/TEAMTests` have not been run.

## How we score

- Photos: 500 val and 1,000 test from COCO val2017, no overlap. The lists are in `splits/splits.json`.
- Objects: no crowds, and at least 100 pixels.
- Click 1 is the point deepest inside the object. The decoder gives several masks and we keep its best guess.
- Clicks 2 to 5 go to the middle of the biggest mistake. All clicks so far are passed again.
- Box: the true box.
- The score is mIoU: how much the mask overlaps the true one, from 0 to 100.
