"""Pruning sensitivity scan: how much accuracy does each encoder part lose when pruned?

[Concept] How does it work ? 
  1. Load 100 test photos and their correct outlines once.
  2. Score the normal (unpruned) model on them.
  3. For each part (stage0..4, neck) and each cut size (25/50/75%): copy the model, cut only that part, score it, throw the copy away.
  4. Print how many points each cut lost. Small loss = safe to prune.

Technichal Details: 
For every group (stage0..stage4, neck) and every ratio (default 25/50/75%), this copies the stock
L0 model, prunes only that group's mid channels (team_sam/prune.py), and runs the frozen eval
protocol (1/3/5-click + box mIoU) on the first N val images. No fine-tuning: the point is to rank
groups by how fragile they are, not to get final numbers.

Outputs: results/sensitivity/runs.jsonl (one line per run), summary.csv, and a printed table.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from team_sam.data import eligible_instances, image_path, load_coco, load_splits 
from team_sam.evaluate import TorchSegmenter, box_iou, click_ious 
from team_sam.model import EfficientViTSamPredictor, load_sam 
from team_sam.prune import (GROUPS, apply_spec, calibrate, count_params, encoder_macs, parse_spec, prune_group,
                            prune_sequential, recalibrate_bn)

METRICS = ("iou@1", "iou@3", "iou@5", "iou_box")


# Load the photos once (re-reading them for all 19 runs would be slow)
def load_eval_set(limit: int):
    """Read the first `limit` val images and their GT masks once, so every run reuses them."""
    coco = load_coco("val2017")
    ids = load_splits()["val"][:limit]
    items = []
    for img_id in ids:
        bgr = cv2.imread(str(image_path(coco, img_id)))
        items.append((img_id, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), eligible_instances(coco, img_id)))
    return items


# Scoring: the exact same test as the team's baseline (team_sam/evaluate.py) 
# For each object: simulate 1, 3 and 5 clicks, and a box drawn around it. Score = IoU, i.e. how much
# the predicted outline overlaps the correct one (1.0 = perfect). Returns the average of each.
@torch.no_grad()
def evaluate(sam, items) -> dict:
    seg = TorchSegmenter(EfficientViTSamPredictor(sam))
    scores = {m: [] for m in METRICS}
    for _, rgb, insts in items:
        seg.set_image(rgb)
        for inst in insts:
            c = click_ious(seg, inst.mask, 5)
            scores["iou@1"].append(c[0])
            scores["iou@3"].append(c[2])
            scores["iou@5"].append(c[4])
            scores["iou_box"].append(box_iou(seg, inst.mask, inst.box_xyxy))
    out = {m: float(np.mean(v)) for m, v in scores.items()}
    out["num_instances"] = len(scores["iou@1"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100, help="number of val images (500 = full val)")
    ap.add_argument("--groups", nargs="+", default=None, help="parts to scan one at a time (default: all 6)")
    ap.add_argument("--combos", nargs="+", default=[],
                    help="cut several parts in one run, e.g. stage4:0.25,stage3:0.25 (one run per combo)")
    ap.add_argument("--ratios", nargs="+", type=float, default=[0.25, 0.5, 0.75])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--bn-recal", type=int, default=0,
                    help="after each cut, recompute BatchNorm averages in the cut blocks on N val photos (e.g. 64)")
    ap.add_argument("--importance", choices=["weight", "activation"], default="weight",
                    help="weight = Lab 2 rule (weight size). activation = weight size x value size on photos")
    ap.add_argument("--bias-correct", action="store_true",
                    help="after each cut, add back the average of the removed channels (team_sam/prune.py _correct_bias)")
    ap.add_argument("--reconstruct", action="store_true",
                    help="refit each cut block's reader on the kept channels by least squares (includes --bias-correct)")
    ap.add_argument("--calib-photos", type=int, default=None,
                    help="val photos (not among the scored ones) used to measure channels. 64 recommended with --reconstruct")
    ap.add_argument("--sequential", action="store_true",
                    help="cut blocks one at a time, measuring each after the earlier cuts (team_sam/prune.py prune_sequential)")
    ap.add_argument("--save", action="store_true",
                    help="also save each cut model as <out>/models/<name>.pt (load with team_sam.prune.load_pruned, "
                         "export with export/export_coreml.py --pruned)")
    ap.add_argument("--bn-recal-scope", choices=["block", "output"], default="block",
                    help="with --bn-recal: re-measure every BatchNorm in the cut blocks, or only the one after the reader layer")
    args = ap.parse_args()
    if args.groups is None:
        args.groups = [] if args.combos else GROUPS
    if args.reconstruct:
        args.bias_correct = True
    if args.calib_photos is None:
        args.calib_photos = 64 if args.reconstruct else 16  # reconstruction needs more samples (stage 4: 3072 channels)
    if args.sequential and not (args.bias_correct or args.importance == "activation"):
        ap.error("--sequential only changes something with --bias-correct or --importance activation")
    if args.out is None:  # keep the two importance rules in separate folders
        args.out = REPO / "results" / ("sensitivity" if args.importance == "weight" else "sensitivity_activation")
        if args.reconstruct:
            args.out = args.out.with_name(args.out.name + "_recon")
        elif args.bias_correct:
            args.out = args.out.with_name(args.out.name + "_biascorr")
        if args.sequential:
            args.out = args.out.with_name(args.out.name + "_seq")
        if args.bn_recal:
            args.out = args.out.with_name(args.out.name + "_bnrecal" + ("_out" if args.bn_recal_scope == "output" else ""))

    #if Colab disconnected, reload finished runs and skip them 

    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "runs.jsonl"
    done = {}
    if runs_path.exists():
        for line in runs_path.read_text().splitlines():
            r = json.loads(line)
            if r["limit"] == args.limit:
                done[(r["group"], r["ratio"])] = r

    print(f"device={args.device}  images={args.limit}  loading eval set...", flush=True)
    items = load_eval_set(args.limit)
    # Load the real model once. Each run below works on a copy of it, so the original stays untouched.
    base = load_sam(weights=args.weights, device="cpu")
    if args.importance == "activation" or args.bias_correct:
        # Measure channel values on val photos that are NOT among the scored ones
        n = args.calib_photos
        extra = load_eval_set(min(args.limit + n, len(load_splits()["val"])))[args.limit:]
        calib = [base.transform(rgb) for _, rgb, _ in (extra or items[:n])]  # all 500 scored -> reuse n
        if not args.sequential:  # sequential mode measures each block right before cutting it
            # only the parts this scan cuts (the covariance matrices are large)
            used = sorted({g.split(":")[0].split(".")[0] for c in args.combos for g in c.split(",")} | {g.split(".")[0] for g in args.groups})
            calibrate(base.to(args.device), calib, used, use_for_importance=args.importance == "activation", cov=args.reconstruct)
            base = base.cpu()
    base_params = count_params(base.image_encoder)
    base_macs = encoder_macs(base)

    bn_photos = []
    if args.bn_recal:
        # BatchNorm photos: val photos NOT among the scored ones (reuse scored ones only if none are left)
        extra = load_eval_set(min(args.limit + args.bn_recal, len(load_splits()["val"])))[args.limit:]
        bn_photos = [base.transform(rgb) for _, rgb, _ in (extra or items[: args.bn_recal])]

    # The run list. ("none", 0) = unpruned baseline, then every part x cut size
    # A combo is stored with ratio 0 and the whole spec as its name, e.g. ("stage4:0.25,neck:0.25", 0.0)
    plan = [("none", 0.0)] + [(g, r) for g in args.groups for r in args.ratios] + [(c, 0.0) for c in args.combos]
    for k, (group, ratio) in enumerate(plan, 1):
        if (group, ratio) in done:
            print(f"[{k}/{len(plan)}] {group} {ratio:.0%}: already done, skipping")
            continue
        t0 = time.time()
        sam = copy.deepcopy(base).to(args.device).eval()  # fresh copy of the full model
        spec = {}
        if group != "none":
            spec = parse_spec(group.split(",")) if ":" in group else {group: ratio}
            if args.sequential:
                prune_sequential(sam, spec, calib, args.bias_correct, use_for_importance=args.importance == "activation",
                                 reconstruct=args.reconstruct)
            else:
                apply_spec(sam, spec, bias_correct=args.bias_correct, reconstruct=args.reconstruct)  # cut only these parts
        params = count_params(sam.image_encoder)
        macs = encoder_macs(sam.cpu())
        sam = sam.to(args.device).eval()
        if group != "none" and args.bn_recal:
            recalibrate_bn(sam, bn_photos, list(spec), scope=args.bn_recal_scope)  # fix stale BatchNorm averages after the cut
        res = evaluate(sam, items)  # score the cut model
        row = {
            "group": group,
            "ratio": ratio,
            "limit": args.limit,
            **res,
            "encoder_params_M": params / 1e6,
            "encoder_fp16_MB": params * 2 / 2**20,  # MiB, same unit as the 59 MB export
            "params_removed_pct": 100 * (1 - params / base_params),
            "encoder_GMACs": macs / 1e9,
            "macs_removed_pct": 100 * (1 - macs / base_macs),
            "seconds": time.time() - t0,
        }
        if args.save and spec:
            name = "_".join(f"{g}-{int(round(r * 100))}" for g, r in spec.items())  # same naming as finetune_pruned.py
            (args.out / "models").mkdir(exist_ok=True)
            torch.save({"spec": spec, "state_dict": sam.cpu().state_dict(), "results": res}, args.out / "models" / f"{name}.pt")
            row["model"] = str(args.out / "models" / f"{name}.pt")
        # Save run
        with open(runs_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        done[(group, ratio)] = row
        print(
            f"[{k}/{len(plan)}] {group:6s} {ratio:4.0%}  1-click {res['iou@1']:.3f}  box {res['iou_box']:.3f}"
            f"  size {row['encoder_fp16_MB']:.1f} MB  MACs -{row['macs_removed_pct']:.1f}%  ({row['seconds']:.0f}s)",
            flush=True,
        )
        del sam
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Summary table. Drop = baseline score - cut score, in points (x100) 
    # Summary: accuracy drop in mIoU points vs. the unpruned model on the same images.
    b = done[("none", 0.0)]
    rows = sorted((r for r in done.values() if r["group"] != "none"), key=lambda r: (r["group"], r["ratio"]))
    fields = ["group", "ratio", *[f"drop_{m}" for m in METRICS], "encoder_fp16_MB", "params_removed_pct", "macs_removed_pct"]
    with open(args.out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({
                "group": r["group"], "ratio": r["ratio"],
                **{f"drop_{m}": round(100 * (b[m] - r[m]), 2) for m in METRICS},
                "encoder_fp16_MB": round(r["encoder_fp16_MB"], 1),
                "params_removed_pct": round(r["params_removed_pct"], 1),
                "macs_removed_pct": round(r["macs_removed_pct"], 1),
            })

    print(f"\nUnpruned on these {args.limit} images: 1-click {100*b['iou@1']:.1f}, 3-click {100*b['iou@3']:.1f}, "
          f"5-click {100*b['iou@5']:.1f}, box {100*b['iou_box']:.1f} mIoU;  encoder {b['encoder_fp16_MB']:.1f} MB, "
          f"{b['encoder_GMACs']:.1f} GMACs")
    print("Accuracy DROP in mIoU points (smaller = safer to prune):")
    print(f"{'group':7s}{'cut':>5s}{'1-click':>9s}{'3-click':>9s}{'5-click':>9s}{'box':>7s}{'size':>9s}{'-MACs':>8s}")
    for r in rows:
        d = [100 * (b[m] - r[m]) for m in METRICS]
        print(f"{r['group']:7s}{r['ratio']:5.0%}{d[0]:9.1f}{d[1]:9.1f}{d[2]:9.1f}{d[3]:7.1f}"
              f"{r['encoder_fp16_MB']:7.1f}MB{r['macs_removed_pct']:7.1f}%")


if __name__ == "__main__":
    main()