"""8-bit quantization sensitivity scan: how much accuracy does each encoder layer lose when its
weights are stored in 8 bits?

[Concept] How does it work?
  1. Load the first N val photos and their correct outlines once.
  2. Score the unquantized FP16 Core ML encoder on them (the baseline).
  3. For each of the encoder's 69 conv layers: quantize ONLY that layer to 8 bits, score it, throw it
     away. Then the same for each whole part (stage0..stage4, neck), and for everything at once.
  4. Print how many points each one lost. Small loss = safe to quantize.

Technical details:
  - Same 8-bit settings as export/quantize_coreml.py: int8, linear symmetric, one scale per output
    channel, weight-only (activations and compute stay FP16).
  - Single-layer runs quantize the layer even if it is below quantize_coreml.py's size threshold
    (2,048 values), so every layer gets a number; the `quantized_by_default` column says which
    layers the real script touches.
  - Scored with the frozen eval protocol (team_sam/evaluate.py: 1/3/5 clicks + box mIoU), with the
    stock FP16 decoder, on --compute-units (default CPU_AND_GPU, the team baseline setting).
  - Also records how far the encoder output moves (cosine similarity and relative error of the
    256x64x64 embedding vs. the unquantized encoder, same photos), and how much 8-bit rounding
    changes the layer's own weights (relative weight error). These need no labels and are less noisy
    than mIoU on a small set.
  - Layer names come from the PyTorch model: Core ML drops them, so convs are matched by program
    order, which lines up 1:1 with the PyTorch conv order (all 69 weight shapes match; checked at
    startup).
  - Resumable: finished runs are kept in runs.jsonl and skipped.

Outputs: results/quant_sensitivity/runs.jsonl (one line per run), layers.csv, parts.csv.

  python scripts/quant_sensitivity_scan.py --encoder coreml/L0_encoder_fp16.mlpackage \
      --decoder coreml/L0_decoder_fp16.mlpackage --limit 20
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "export"))

from quantize_coreml import DEFAULT_KEEP, L0_CONVS, kept_conv_names, conv_ops, weight_shape  # noqa: E402
from team_sam.coreml_backend import CoreMLSegmenter  # noqa: E402
from team_sam.data import eligible_instances, image_path, load_coco, load_splits  # noqa: E402
from team_sam.evaluate import box_iou, click_ious  # noqa: E402

METRICS = ("iou@1", "iou@3", "iou@5", "iou_box")
DEFAULT_THRESHOLD = 2048  # quantize_coreml.py: only weights with more values than this are quantized


def load_eval_set(limit: int):
    coco = load_coco("val2017")
    items = []
    for img_id in load_splits()["val"][:limit]:
        import cv2

        bgr = cv2.imread(str(image_path(coco, img_id)))
        items.append((img_id, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), eligible_instances(coco, img_id)))
    return items


def layer_table(model: ct.models.MLModel) -> list[dict]:
    """One entry per conv in program order: Core ML op name, PyTorch name, part, weights."""
    import torch.nn as nn

    from team_sam.model import load_sam

    ops = conv_ops(model)
    mods = dict(load_sam().image_encoder.named_modules())
    torch_convs = [(n, m) for n, m in mods.items() if isinstance(m, nn.Conv2d)]
    if len(ops) != len(torch_convs):
        raise SystemExit(f"{len(ops)} Core ML convs vs {len(torch_convs)} PyTorch convs")
    parts = [p for p, n in L0_CONVS.items() for _ in range(n)]
    table = []
    for i, (op, (tname, tmod), part) in enumerate(zip(ops, torch_convs, parts)):
        shape = weight_shape(op)
        w = _weight_val(op)
        # Pruned models keep the same layers with fewer channels, so only the stock layout is named.
        if shape != tuple(tmod.weight.shape):
            tname = f"(shape differs from stock: {tuple(tmod.weight.shape)}) {tname}"
        table.append({
            "index": i,
            "part": part,
            "torch_name": tname.replace("backbone.", "").replace(".op_list", "").replace(".main", ""),
            "op": op.name,
            "shape": list(shape),
            "params": int(np.prod(shape)),
            "quantized_by_default": bool(np.prod(shape) > DEFAULT_THRESHOLD),
            "weight_rel_error": _int8_rel_error(w),
            "outlier_ratio": _outlier_ratio(w),
            "bn_gain_median": _bn_gain(mods, tname),
        })
    return table


def _bn_gain(mods: dict, conv_name: str) -> float | None:
    """Median |gamma| / sqrt(var + eps) of the BatchNorm right after this conv (None if there is none).
    Core ML folds this gain into the conv weights; a large gain means the layer's output, and its
    8-bit error, enter the residual stream at a large size."""
    import torch

    bn = getattr(mods.get(conv_name.rsplit(".", 1)[0]), "norm", None)
    if not isinstance(bn, torch.nn.BatchNorm2d):
        return None
    return float((bn.weight.abs() / torch.sqrt(bn.running_var + bn.eps)).median())


def _weight_val(op) -> np.ndarray:
    w = op.weight
    while w.val is None and w.op is not None and "x" in w.op.inputs:
        w = w.op.inputs["x"]
    return np.asarray(w.val, dtype=np.float32)


def _int8_rel_error(w: np.ndarray) -> float:
    """||W - int8(W)|| / ||W|| with the same per-output-channel symmetric scheme coremltools uses."""
    flat = w.reshape(w.shape[0], -1)
    scale = np.abs(flat).max(1, keepdims=True) / 127
    scale[scale == 0] = 1
    q = np.clip(np.round(flat / scale), -127, 127) * scale
    return float(np.linalg.norm(flat - q) / (np.linalg.norm(flat) + 1e-12))


def _outlier_ratio(w: np.ndarray) -> float:
    """Median over output channels of max|w| / mean|w|: how spiky a channel is (spiky = coarse 8-bit grid)."""
    a = np.abs(w.reshape(w.shape[0], -1))
    return float(np.median(a.max(1) / (a.mean(1) + 1e-12)))


def score(seg: CoreMLSegmenter, items, ref_emb: list[np.ndarray] | None):
    scores = {m: [] for m in METRICS}
    embs, cos, rel = [], [], []
    for k, (_, rgb, insts) in enumerate(items):
        seg.set_image(rgb)
        e = seg.emb.ravel().astype(np.float64)
        embs.append(e)
        if ref_emb is not None:
            r = ref_emb[k]
            cos.append(float(e @ r / (np.linalg.norm(e) * np.linalg.norm(r))))
            rel.append(float(np.linalg.norm(e - r) / np.linalg.norm(r)))
        for inst in insts:
            c = click_ious(seg, inst.mask, 5)
            scores["iou@1"].append(c[0])
            scores["iou@3"].append(c[2])
            scores["iou@5"].append(c[4])
            scores["iou_box"].append(box_iou(seg, inst.mask, inst.box_xyxy))
    out = {m: float(np.mean(v)) for m, v in scores.items()}
    out["num_instances"] = len(scores["iou@1"])
    if ref_emb is not None:
        out["emb_cosine"] = float(np.mean(cos))
        out["emb_cosine_min"] = float(np.min(cos))
        out["emb_rel_error"] = float(np.mean(rel))
    return out, embs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", type=Path, default=REPO / "coreml" / "L0_encoder_fp16.mlpackage")
    ap.add_argument("--decoder", type=Path, default=REPO / "coreml" / "L0_decoder_fp16.mlpackage")
    ap.add_argument("--limit", type=int, default=20, help="number of val images")
    ap.add_argument("--compute-units", default="CPU_AND_GPU")
    ap.add_argument("--only", nargs="+", default=None,
                    help="run only these configs, e.g. L13 L28 stage4 all (default: everything)")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "quant_sensitivity")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "runs.jsonl"
    setting = {"encoder": args.encoder.name, "limit": args.limit, "compute_units": args.compute_units}
    done = {}
    if runs_path.exists():
        for line in runs_path.read_text().splitlines():
            r = json.loads(line)
            if all(r.get(k) == v for k, v in setting.items()):
                done[r["config"]] = r

    base = ct.models.MLModel(str(args.encoder), skip_model_load=True)
    layers = layer_table(base)
    names = [l["op"] for l in layers]
    by_part = {p: [l["op"] for l in layers if l["part"] == p] for p in L0_CONVS}
    default_quant, _ = kept_conv_names(base, DEFAULT_KEEP)

    # (config, conv op names to quantize, weight_threshold)
    plan = [("none", [], DEFAULT_THRESHOLD)]
    plan += [(f"L{l['index']}", [l["op"]], 0) for l in layers]
    plan += [(p, by_part[p], DEFAULT_THRESHOLD) for p in L0_CONVS]
    plan += [("all", names, DEFAULT_THRESHOLD), ("w8_default", default_quant, DEFAULT_THRESHOLD)]
    if args.only:
        plan = [p for p in plan if p[0] in set(args.only) | {"none"}]

    print(f"{len(plan)} runs, {args.limit} val images, {args.compute_units}; loading eval set...", flush=True)
    items = load_eval_set(args.limit)
    tmp = Path(tempfile.mkdtemp(prefix="qscan_"))
    ref_emb = None
    try:
        for k, (config, quant, thr) in enumerate(plan, 1):
            if config in done and config != "none":
                print(f"[{k}/{len(plan)}] {config}: already done, skipping", flush=True)
                continue
            t0 = time.time()
            path = args.encoder
            if quant:
                op_cfg = cto.OpLinearQuantizerConfig(
                    mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=thr
                )
                q = cto.linear_quantize_weights(base, cto.OptimizationConfig(op_name_configs={n: op_cfg for n in quant}))
                path = tmp / "enc.mlpackage"
                if path.exists():
                    shutil.rmtree(path)
                q.save(str(path))
            seg = CoreMLSegmenter(str(path), str(args.decoder), args.compute_units)
            if config == "none":
                # Always rerun the baseline: its embeddings are the reference for every other run.
                res, ref_emb = score(seg, items, None)
                res.update(emb_cosine=1.0, emb_cosine_min=1.0, emb_rel_error=0.0)
                if "none" in done:
                    drift = max(abs(res[m] - done["none"][m]) for m in METRICS)
                    if drift > 1e-6:
                        raise SystemExit(f"baseline changed by {drift:.4f} since earlier runs; delete {runs_path}")
                    print(f"[{k}/{len(plan)}] none: baseline reproduced", flush=True)
                    continue
            else:
                res, _ = score(seg, items, ref_emb)
            row = {"config": config, **setting, "num_convs_quantized": len(quant), **res,
                   "seconds": round(time.time() - t0, 1)}
            with open(runs_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            done[config] = row
            print(f"[{k}/{len(plan)}] {config:10s} 1-click {100*res['iou@1']:.1f}  box {100*res['iou_box']:.1f}  "
                  f"cos {res['emb_cosine']:.4f}  ({row['seconds']:.0f}s)", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    b = done["none"]

    def drops(r):
        return {f"drop_{m}": round(100 * (b[m] - r[m]), 2) for m in METRICS}

    def emb(r):
        return {"emb_cosine": round(r["emb_cosine"], 5), "emb_rel_error": round(r["emb_rel_error"], 4)}

    lrows = []
    for l in layers:
        r = done.get(f"L{l['index']}")
        if r is None:
            continue
        lrows.append({
            "index": l["index"], "part": l["part"], "layer": l["torch_name"],
            "shape": "x".join(map(str, l["shape"])), "params": l["params"],
            "quantized_by_default": l["quantized_by_default"],
            "kept_fp16_by_default": l["op"] not in default_quant and l["quantized_by_default"],
            **drops(r), **emb(r),
            "weight_rel_error": round(l["weight_rel_error"], 5), "outlier_ratio": round(l["outlier_ratio"], 1),
            "bn_gain_median": None if l["bn_gain_median"] is None else round(l["bn_gain_median"], 2),
        })
    if lrows:
        with open(args.out / "layers.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lrows[0]))
            w.writeheader()
            w.writerows(lrows)
    prows = [{"config": c, "num_convs_quantized": done[c]["num_convs_quantized"], **drops(done[c]), **emb(done[c])}
             for c in [*L0_CONVS, "all", "w8_default"] if c in done]
    if prows:
        with open(args.out / "parts.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(prows[0]))
            w.writeheader()
            w.writerows(prows)

    print(f"\nUnquantized FP16 on these {args.limit} images ({b['num_instances']} objects): 1-click "
          f"{100*b['iou@1']:.1f}, 3-click {100*b['iou@3']:.1f}, 5-click {100*b['iou@5']:.1f}, box {100*b['iou_box']:.1f}")
    print("Accuracy DROP in mIoU points when quantizing (smaller = safer; negative = slightly better):")
    print(f"{'config':11s}{'1-click':>8s}{'3-click':>8s}{'5-click':>8s}{'box':>7s}{'cosine':>9s}")
    for r in prows:
        print(f"{r['config']:11s}{r['drop_iou@1']:8.1f}{r['drop_iou@3']:8.1f}{r['drop_iou@5']:8.1f}"
              f"{r['drop_iou_box']:7.1f}{r['emb_cosine']:9.4f}")
    print("\n15 most sensitive single layers (by embedding cosine):")
    for r in sorted(lrows, key=lambda r: r["emb_cosine"])[:15]:
        print(f"  L{r['index']:<3d}{r['layer']:52s}{r['shape']:>14s}  cos {r['emb_cosine']:.4f}  "
              f"1-click {-r['drop_iou@1']:+.1f}  box {-r['drop_iou_box']:+.1f}"
              f"{'  (kept FP16 by default)' if r['kept_fp16_by_default'] else ''}")


if __name__ == "__main__":
    main()
