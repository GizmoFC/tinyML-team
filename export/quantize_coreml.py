"""8-bit weight-only quantization of exported Core ML models (proposal section 3.2).

Works on any .mlpackage written by export/export_coreml.py, stock or pruned, because it only
looks at the Core ML model's weights, not at how they were made:

  stock:   python export/export_coreml.py                      -> coreml/L0_encoder_fp16.mlpackage
  pruned:  python export/export_coreml.py --pruned model.pt    -> coreml/L0_stage4-50_encoder_fp16.mlpackage
  then:    python export/quantize_coreml.py coreml/*_encoder_fp16.mlpackage
           -> coreml/L0_encoder_w8.mlpackage, coreml/L0_stage4-50_encoder_w8.mlpackage

Every model gets the same settings so the comparison stays fair:
  - int8, linear symmetric, one scale per output channel (coremltools linear_quantize_weights)
  - weight tensors with fewer than --weight-threshold elements stay FP16 (biases, norms, tiny convs)
  - activations and compute stay FP16; weights are dequantized on the fly ("weight-only")
  - no calibration data needed (post-training)
  - the conv layers named by --keep-fp16 stay FP16 (default: proj3 proj4, see below)

Which layers stay FP16 (--keep-fp16):
  Quantizing every conv costs ~15 points of one-click mIoU. Nearly all of that comes from the 1x1
  output conv of each block in stages 3 and 4 ("proj3", "proj4", 5 layers each; see
  results/quant_sensitivity/). Each is followed by a BatchNorm with a large gain (median 14-83x vs ~2x
  for similar layers), so its 8-bit error enters the residual stream at a large size. It happens
  with FP32 compute too, so it is a weight-precision problem, not the FP16 issue. Parts you can name:
  stage0..stage4, neck (every conv in that part) and proj3, proj4. Use --keep-fp16 none to quantize
  everything. The default config writes *_w8; any other choice is spelled out in the file name.

  Core ML drops PyTorch module names, so parts are found by position: conv ops in program order,
  split with the L0 layout below (checked against the --per-stage exports). Pruning never adds or
  removes convs, so the same positions hold for pruned models; the script still checks the count and
  that every proj layer is a 1x1 conv with the block's output width.

Quantize only the encoder. The proposal keeps the decoder fixed, so every variant pairs with the
stock L0_decoder_fp16.

For each model it prints size on disk and effective bits per weight (weight file bits / number of
weight values, so per-channel scales count as overhead), and appends a row to --log.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np


# Number of conv ops (with a 4-D weight) per part of the L0 encoder, in program order.
L0_CONVS = {"stage0": 3, "stage1": 4, "stage2": 4, "stage3": 15, "stage4": 31, "neck": 12}
# Position, within its stage, of each block's 1x1 output conv, and that block's output width.
PROJ = {"proj3": ("stage3", [2, 5, 8, 11, 14], 256), "proj4": ("stage4", [2, 9, 16, 23, 30], 512)}
DEFAULT_KEEP = ["proj3", "proj4"]


def conv_ops(model: ct.models.MLModel) -> list:
    """Conv ops in program order."""
    from coremltools.models import utils

    prog = utils._convert_model_spec_to_pymil_prog(
        model, model.get_spec().specificationVersion, utils._milproto_to_pymil.load
    )
    return [op for op in prog.functions["main"].operations if op.op_type == "conv"]


def weight_shape(op) -> tuple:
    w = op.weight
    while w.val is None and w.op is not None and "x" in w.op.inputs:  # FP32 models: const -> cast -> conv
        w = w.op.inputs["x"]
    return tuple(w.val.shape)


def kept_conv_names(model: ct.models.MLModel, keep: list[str]) -> tuple[list[str], list[str]]:
    """(names of convs to quantize, names of convs kept FP16)."""
    ops = conv_ops(model)
    if len(ops) != sum(L0_CONVS.values()):
        raise SystemExit(f"expected {sum(L0_CONVS.values())} conv ops (EfficientViT-SAM-L0 encoder), found {len(ops)}")
    parts, i = {}, 0
    for part, n in L0_CONVS.items():
        parts[part] = ops[i : i + n]
        i += n
    kept = set()
    for k in keep:
        if k in L0_CONVS:
            kept |= {op.name for op in parts[k]}
        elif k in PROJ:
            stage, idx, width = PROJ[k]
            for j in idx:
                op = parts[stage][j]
                shape = weight_shape(op)
                if shape[0] != width or shape[2:] != (1, 1):
                    raise SystemExit(f"{k}: conv {j} of {stage} has weight {shape}, expected ({width}, *, 1, 1)")
                kept.add(op.name)
        else:
            raise SystemExit(f"unknown part {k!r}; choose from {list(L0_CONVS) + list(PROJ)} or none")
    return [op.name for op in ops if op.name not in kept], sorted(kept)


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def weight_file_size(pkg: Path) -> int:
    return sum(f.stat().st_size for f in pkg.rglob("weight.bin"))


def count_weights(model: ct.models.MLModel) -> int:
    """Number of values stored in all of the model's constant tensors."""
    meta = cto.get_weights_metadata(model, weight_threshold=0)
    return int(sum(np.asarray(m.val).size for m in meta.values()))


def output_path(src: Path, out_dir: Path | None, keep: list[str]) -> Path:
    tag = "w8" if keep == DEFAULT_KEEP else "w8-keep-" + "-".join(keep) if keep else "w8-all"
    stem = src.name.removesuffix(".mlpackage")
    stem = stem.replace("_fp16", f"_{tag}") if "_fp16" in stem else f"{stem}_{tag}"
    return (out_dir or src.parent) / f"{stem}.mlpackage"


def quantize(src: Path, dst: Path, weight_threshold: int, keep: list[str]) -> dict:
    model = ct.models.MLModel(str(src), skip_model_load=True)
    n = count_weights(model)
    to_quantize, kept = kept_conv_names(model, keep)
    op_config = cto.OpLinearQuantizerConfig(
        mode="linear_symmetric",
        dtype="int8",
        granularity="per_channel",
        weight_threshold=weight_threshold,
    )
    config = cto.OptimizationConfig(op_name_configs={name: op_config for name in to_quantize})
    q = cto.linear_quantize_weights(model, config=config)
    q.short_description = (model.short_description + " " if model.short_description else "") + (
        "Weights: int8 per-channel (weight-only). "
        f"Left unquantized: {', '.join(keep) if keep else 'nothing'}."
    )
    if dst.exists():
        shutil.rmtree(dst)
    q.save(str(dst))
    return {
        "src": str(src),
        "dst": str(dst),
        "weight_threshold": weight_threshold,
        "keep_fp16": keep,
        "convs_kept_fp16": len(kept),
        "num_weights": n,
        "size_MB_before": dir_size(src) / 2**20,
        "size_MB_after": dir_size(dst) / 2**20,
        "bits_per_weight_before": 8 * weight_file_size(src) / n,
        "bits_per_weight_after": 8 * weight_file_size(dst) / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", type=Path, help="FP16 .mlpackage files (encoders)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: next to each input)")
    ap.add_argument("--weight-threshold", type=int, default=2048,
                    help="leave weight tensors smaller than this in FP16 (coremltools default)")
    ap.add_argument("--keep-fp16", nargs="+", default=DEFAULT_KEEP, metavar="PART",
                    help=f"parts whose convs stay FP16: {', '.join(list(L0_CONVS) + list(PROJ))}, or none "
                         f"(default: {' '.join(DEFAULT_KEEP)})")
    ap.add_argument("--log", type=Path, default=Path("results/quantization.jsonl"),
                    help="append one JSON row per model here")
    args = ap.parse_args()
    keep = [] if args.keep_fp16 == ["none"] else args.keep_fp16

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    for src in args.models:
        if not src.name.endswith(".mlpackage") or not src.is_dir():
            raise SystemExit(f"{src}: not an .mlpackage folder")
        if "_w8" in src.name:
            print(f"skip {src.name}: already quantized")
            continue
        if "decoder" in src.name:
            print(f"warning: {src.name} looks like a decoder; the proposal only quantizes the encoder")
        row = quantize(src, output_path(src, args.out, keep), args.weight_threshold, keep)
        with open(args.log, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"{src.name} -> {Path(row['dst']).name}: "
            f"{row['size_MB_before']:.1f} -> {row['size_MB_after']:.1f} MB, "
            f"{row['bits_per_weight_before']:.2f} -> {row['bits_per_weight_after']:.2f} bits/weight "
            f"({row['num_weights'] / 1e6:.2f}M weights, {row['convs_kept_fp16']} convs left unquantized)"
        )


if __name__ == "__main__":
    main()
