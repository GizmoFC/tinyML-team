# 8-bit quantization sensitivity (Nov 30 – Dec 1)

Which encoder layers can have their weights stored in 8 bits without hurting accuracy? Run on an
Apple-silicon Mac, Core ML, compute units CPU + GPU (the team baseline setting), stock FP16 decoder.
8-bit = int8, linear symmetric, one scale per output channel, weight-only (activations and compute stay
FP16), the same settings as `export/quantize_coreml.py`.

![Per-layer sensitivity](layer_sensitivity.svg)

## Result

- Quantizing the whole encoder costs about 15–17 points of one-click mIoU.
- **Almost all of that comes from 10 of the 69 conv layers:** the 1x1 conv that ends each MBConv block
  in stages 3 and 4 (`point_conv`; L13, L16, L19, L22, L25 in stage 3 and L28, L35, L42, L49, L56 in
  stage 4). They are the 10 most sensitive layers in the scan, and the 11th (L67, in the neck) moves
  the output less than any of them.
- **Each of those 10 is followed by a BatchNorm with a large gain:** median 14–83x in stage 3 and 22–29x (3x for L28)
  in stage 4. The similar-looking attention output convs in stage 4 (`context_module.proj`) have gains
  of about 2x and are not sensitive at all. Core ML folds the gain into the conv weights. With one scale
  per output channel the weights themselves round no worse than elsewhere (`weight_rel_error` is about
  0.9% for these layers, against 0.3–2% for the rest). But the error is added into the main (residual)
  signal at a large size, and every later block sees it. L28, the least sensitive of the 10, also has
  the smallest gain (3x).
- **The damage comes from the weights, not FP16 math:** it is the same when the model computes in FP32
  (preliminary test below).
- **The fix:** keep those 10 layers FP16. That is now the default in `export/quantize_coreml.py`
  (`--keep-fp16 proj3 proj4`). The result is 40.2 MB instead of 58.7 MB, with accuracy within 0.4 points
  of FP16 on 100 images.

## 1. Per-layer scan (`scripts/quant_sensitivity_scan.py`)

For each of the 69 conv layers, quantize only that layer, score it, and compare with the unquantized
FP16 encoder on the same photos. The same is done for each whole part and for everything at once. The
scan uses the first 20 val images (114 objects).

Columns in `layers.csv` (one row per layer, in model order):

| Column | Meaning |
|---|---|
| `index`, `part`, `layer`, `shape`, `params` | position (L0–L68), encoder part, PyTorch module name, weight shape and size |
| `quantized_by_default` | False for layers under 2,048 weights, which the real script leaves FP16 anyway (only L0). The scan quantizes them regardless |
| `kept_fp16_by_default` | one of the 10 layers `quantize_coreml.py` keeps FP16 |
| `drop_iou@1/3/5`, `drop_iou_box` | mIoU drop in points against unquantized FP16; negative means slightly better |
| `emb_cosine`, `emb_rel_error` | how far the 256x64x64 encoder output moves (1.0 / 0.0 = unchanged), averaged over the 20 photos |
| `weight_rel_error` | how much 8-bit rounding changes the layer's own weights, as relative L2 |
| `outlier_ratio` | median per output channel of max\|w\| / mean\|w\| |
| `bn_gain_median` | median \|gamma\| / sqrt(var + eps) of the BatchNorm after the conv; empty if there is none |

The table counts drops as points of mIoU lost, so negative is slightly better. Unquantized FP16 on these
20 images scores 54.9 / 74.3 / 79.2 / 80.4.

| Quantized | Convs | 1 click | 3 clicks | 5 clicks | Box | Output cosine |
|---|---|---|---|---|---|---|
| stage0 | 3 | 0.3 | 0.8 | -0.5 | 0.1 | 0.9994 |
| stage1 | 4 | -0.8 | -0.2 | 0.0 | 0.0 | 0.9997 |
| stage2 | 4 | 0.1 | -0.1 | -0.6 | 0.0 | 0.9999 |
| stage3 | 15 | **12.6** | 3.6 | 3.0 | 2.5 | 0.8536 |
| stage4 | 31 | **3.9** | 0.2 | 1.1 | 0.2 | 0.8854 |
| neck | 12 | -0.3 | -1.2 | -0.6 | 0.0 | 0.9965 |
| everything | 69 | **14.7** | 4.4 | 2.4 | 2.8 | 0.7923 |
| everything except the 10 (default) | 59 | -1.1 | -0.1 | 0.2 | 0.0 | 0.9958 |

Most sensitive single layers:

| Layer | Name | Shape | Output cosine | 1-click drop | BN gain |
|---|---|---|---|---|---|
| L19 | stages.3.2.point_conv | 256x1024x1x1 | 0.9353 | 5.3 | 61 |
| L35 | stages.4.1.local_module.point_conv | 512x3072x1x1 | 0.9482 | 3.1 | 22 |
| L42 | stages.4.2.local_module.point_conv | 512x3072x1x1 | 0.9664 | 2.4 | 24 |
| L16 | stages.3.1.point_conv | 256x1024x1x1 | 0.9809 | 3.7 | 83 |
| L49 | stages.4.3.local_module.point_conv | 512x3072x1x1 | 0.9809 | -1.0 | 25 |
| L25 | stages.3.4.point_conv | 256x1024x1x1 | 0.9810 | 1.1 | 66 |
| L22 | stages.3.3.point_conv | 256x1024x1x1 | 0.9893 | 1.2 | 58 |
| L13 | stages.3.0.point_conv | 256x2048x1x1 | 0.9909 | 2.6 | 14 |
| L56 | stages.4.4.local_module.point_conv | 512x3072x1x1 | 0.9928 | -0.3 | 29 |
| L28 | stages.4.0.point_conv | 512x6144x1x1 | 0.9963 | 0.2 | 3 |
| L67 *(next, not kept)* | neck.middle.3.point_conv | 256x256x1x1 | 0.9973 | -0.4 | — |

Every other layer stays at 0.9992 or above.

**Reading the numbers.** With only 114 objects, mIoU differences under about 0.5 points are noise,
especially for 3 and 5 clicks: the corrective clicks can land in different places after a tiny change.
Rank layers by output cosine, and use mIoU to confirm the large effects. The baseline is reproduced
exactly on every rerun, so the differences are not run-to-run randomness. L49 has a large output change
but no 1-click loss on these photos, an example of that noise in the other direction.

Rerun: `python scripts/quant_sensitivity_scan.py --encoder coreml/L0_encoder_fp16.mlpackage --decoder coreml/L0_decoder_fp16.mlpackage --limit 20`
(about 2 hours; finished runs in `runs.jsonl` are skipped). It works on pruned encoders too, since layer
positions don't change; give it a new `--out` folder. Figure: `python scripts/plot_quant_sensitivity.py`.

## 2. Checking the fix on 100 images (`validation_100img/`)

Full eval (`team_sam.evaluate --backend coreml --limit 100 --compute-units CPU_AND_GPU`), first 100 val
images, 623 objects, mIoU %. One `.jsonl` per variant (one row per object) and a `.summary.json`;
`sizes.jsonl` has file sizes and bits per weight.

| Encoder | File | Size | Bits/weight | 1 click | 3 clicks | 5 clicks | Box |
|---|---|---|---|---|---|---|---|
| FP32 PyTorch | `../fp32_torch_val.jsonl` | — | 32 | 60.2 | 76.3 | 80.7 | 81.0 |
| FP16 Core ML (baseline) | `../coreml_diagnosis/` | 58.7 MB | 16.00 | 60.0 | 76.1 | 81.3 | 80.9 |
| 8-bit everything | `w8_all` | 29.7 MB | 8.07 | 43.2 | 66.8 | 74.7 | 74.2 |
| 8-bit, 7 most sensitive kept FP16 | `w8_keep7worst` | 35.2 MB | — | 60.1 | 76.1 | 81.3 | 81.1 |
| **8-bit, the 10 kept FP16 (default)** | `w8_default_keep_proj3_proj4` | **40.2 MB** | **10.93** | **60.4** | **76.2** | **81.0** | **80.9** |
| 8-bit, all of stages 3+4 kept FP16 | `w8_keep_stage3_stage4` | 54.3 MB | 14.79 | 60.4 | 76.3 | 80.9 | 80.9 |

The "7 most sensitive" are L16, L19, L22, L25, L35, L42 and L49. They were picked from a 3-photo test
before the full scan; the full scan ranks the same 7 on top. That makes 35.2 MB a candidate if size
matters more, but it needs a check on more images first (the `--keep-fp16` option cannot express it
yet). The pruned `stage4:0.5` encoder with the default goes from 42.0 to 27.3 MB (10.36 bits/weight).

## 3. Preliminary test: is it the weights or FP16 math?

Before the full scan, each part was quantized alone in an FP16 model and in an FP32 model (same weights,
FP32 compute). Cosine of the encoder output against FP32, averaged over 3 benchmark photos
(`ios/TEAMBench/BenchImages/bench_0..2`):

| Part quantized | FP16 model | FP32 model |
|---|---|---|
| stage0 | 0.9991 | 0.9996 |
| stage1 | 0.9992 | 0.9998 |
| stage2 | 0.9995 | 0.9999 |
| stage3 | 0.8745 | 0.8828 |
| stage4 | 0.8745 | 0.8803 |
| neck | 0.9954 | 0.9959 |
| everything | 0.7835 | 0.7938 |

The damage is nearly identical with FP32 compute, so it comes from the 8-bit weights, not from FP16
overflow or rounding. That is a separate problem from the FP16 CPU / Neural Engine issue in
`../coreml_diagnosis/`. These numbers were printed during the session, not saved by a script; the
per-layer scan above supersedes the rest of that early test.

## Not covered yet

- **iPhone:** nothing here has run on the phone yet, so on-device latency and accuracy are still open.
- **Neural Engine:** all runs are on CPU + GPU only. FP16 itself already fails on the Neural Engine
  (see `../coreml_diagnosis/`).
- **Pruned or retrained encoders:** they have their own BatchNorm statistics, so their sensitive layers
  may differ. Rerun the scan on finalists.
