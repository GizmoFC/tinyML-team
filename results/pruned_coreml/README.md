# Pruned encoder in Core ML: FP16 vs 8-bit (Dec 2)

Adan's pruned model **stage4 50% + stage3 25% + neck 25%** (activation importance, `--reconstruct`,
18.6% fewer MACs), exported to Core ML (`pruned_models-2.zip` from the team Drive). Evaluated on the Mac
with the team eval: `team_sam.evaluate --backend coreml --split val --limit 100 --compute-units CPU_AND_GPU`,
stock FP16 decoder, first 100 val images, 623 objects. One `.jsonl` per encoder (one row per object) and
a `.summary.json`.

## Result (mIoU %)

| Encoder | Size | 1 click | 3 clicks | 5 clicks | Box |
|---|---|---|---|---|---|
| Stock FP32 PyTorch | — | 60.2 | 76.3 | 80.7 | 81.0 |
| Stock FP16 Core ML (baseline) | 58.7 MB | 60.0 | 76.1 | 81.3 | 80.9 |
| Stock 8-bit Core ML (default keep) | 40.2 MB | 60.4 | 76.2 | 81.0 | 80.9 |
| Pruned, PyTorch (Adan's notebook) | — | 56.8 | 75.7 | 80.7 | 80.2 |
| **Pruned FP16 Core ML** | **39 MB** | **56.8** | **75.9** | **80.8** | **80.1** |
| **Pruned 8-bit Core ML** (10 sensitive layers kept FP16) | **26 MB** | **56.7** | **75.3** | **80.1** | **79.9** |

- **Fails the 1-point rule:** 1-click is 3.2 points below the FP16 Core ML baseline (56.8 vs 60.0).
  Box prompts lose only about 1 point.
- **Core ML conversion loses nothing:** pruned FP16 Core ML matches Adan's PyTorch numbers (same 56.8
  1-click). No FP16 overflow: the encoder output has no NaN (max |value| 0.86 on the bench photos).
- **8-bit on top of pruning is almost free for 1-click and box:** paired per object, 8-bit minus FP16
  is -0.04 points 1-click (95% CI -0.8 to +0.7) and -0.2 box. It costs about 0.5–0.7 points at 3 and 5
  clicks (CI excludes 0), slightly more than on the stock model.
- **Size:** 26 MB, 56% smaller than the 58.7 MB baseline.

Paired differences per object (points, 95% bootstrap CI over objects):

| Comparison | 1 click | 3 clicks | 5 clicks | Box |
|---|---|---|---|---|
| Pruned FP16 Core ML − stock FP32 PyTorch | -3.39 [-5.02, -1.72] | -0.48 [-1.77, +0.81] | +0.06 [-0.85, +1.06] | -0.87 [-1.47, -0.20] |
| Pruned 8-bit − pruned FP16 | -0.04 [-0.83, +0.72] | -0.52 [-1.06, -0.02] | -0.70 [-1.26, -0.17] | -0.17 [-0.32, -0.03] |
| Pruned 8-bit − stock FP32 PyTorch | -3.43 [-5.11, -1.75] | -1.00 [-2.28, +0.24] | -0.64 [-1.54, +0.25] | -1.04 [-1.69, -0.37] |

(The stock FP16 Core ML baseline has only a summary file, so the paired comparison uses FP32 PyTorch,
which is within 0.2 points of it on 1-click.)

## Not done yet

- **iPhone latency:** not measured. Both encoders can go into TEAMBench as-is.
- **Other pruned combos:** only this one was exported. In Adan's PyTorch results none of the four
  combos meet the 1-point rule; the mildest (stage4 50%) loses 2.7 points 1-click.
- **Sensitivity scan on the pruned model:** the 8-bit keep set was copied from the stock model. The
  small extra loss at 3/5 clicks suggests checking it with `scripts/quant_sensitivity_scan.py --out ...`.

Rerun:

```bash
for v in fp16 w8; do .venv/bin/python -m team_sam.evaluate --split val --limit 100 --backend coreml --encoder coreml/pruned/L0_stage4-50_stage3-25_neck-25_encoder_$v.mlpackage --decoder coreml/L0_decoder_fp16.mlpackage --compute-units CPU_AND_GPU --out results/pruned_coreml/stage4-50_stage3-25_neck-25_$v.jsonl; done
```
