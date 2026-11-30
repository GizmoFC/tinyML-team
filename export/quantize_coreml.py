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


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def weight_file_size(pkg: Path) -> int:
    return sum(f.stat().st_size for f in pkg.rglob("weight.bin"))


def count_weights(model: ct.models.MLModel) -> int:
    """Number of values stored in all of the model's constant tensors."""
    meta = cto.get_weights_metadata(model, weight_threshold=0)
    return int(sum(np.asarray(m.val).size for m in meta.values()))


def output_path(src: Path, out_dir: Path | None) -> Path:
    stem = src.name.removesuffix(".mlpackage")
    stem = stem.replace("_fp16", "_w8") if "_fp16" in stem else stem + "_w8"
    return (out_dir or src.parent) / f"{stem}.mlpackage"


def quantize(src: Path, dst: Path, weight_threshold: int) -> dict:
    model = ct.models.MLModel(str(src), skip_model_load=True)
    n = count_weights(model)
    config = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=weight_threshold,
        )
    )
    q = cto.linear_quantize_weights(model, config=config)
    q.short_description = (model.short_description + " " if model.short_description else "") + (
        "Weights: int8 per-channel (weight-only), activations FP16."
    )
    if dst.exists():
        shutil.rmtree(dst)
    q.save(str(dst))
    return {
        "src": str(src),
        "dst": str(dst),
        "weight_threshold": weight_threshold,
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
    ap.add_argument("--log", type=Path, default=Path("results/quantization.jsonl"),
                    help="append one JSON row per model here")
    args = ap.parse_args()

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
        row = quantize(src, output_path(src, args.out), args.weight_threshold)
        with open(args.log, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"{src.name} -> {Path(row['dst']).name}: "
            f"{row['size_MB_before']:.1f} -> {row['size_MB_after']:.1f} MB, "
            f"{row['bits_per_weight_before']:.2f} -> {row['bits_per_weight_after']:.2f} bits/weight "
            f"({row['num_weights'] / 1e6:.2f}M weights)"
        )


if __name__ == "__main__":
    main()
