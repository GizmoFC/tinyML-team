"""Prune the chosen encoder parts, then retrain (distill) so the model recovers its accuracy.

[Concept] How does it work ?
  1. Load the original model twice: one copy is the TEACHER (left untouched), the other is the STUDENT.
  2. Cut the student's chosen parts (e.g. 50% of stage 4) using team_sam/prune.py.
  3. Retrain the student so its encoder output copies the teacher's, on the 2,000 training photos.
     This is distillation: no correct outlines needed, the teacher's answers are the target.
  4. Score the student before and after retraining with the same test as the baseline, and save it.

Technical Details:
  Only the image encoder is trained. The decoder is shared with the original model and stays frozen.
  Loss = MSE between student and teacher image embeddings (1 x 256 x 64 x 64), the same signal
  EfficientViT-SAM was trained with. BatchNorm statistics are frozen (small batches make them noisy).
  AdamW + cosine learning rate. Images get a random left-right flip.
  Full precision (FP32) by default: in half precision this model's attention overflows and the loss becomes nan.

Usage (Colab GPU, after `scripts/setup_assets.sh --train`):
  python scripts/finetune_pruned.py --prune stage4:0.5 neck:0.25 --epochs 5
  python scripts/finetune_pruned.py --prune neck:0.5 --importance activation --bias-correct --epochs 3

Outputs (results/finetune/<name>/): model.pt (load with team_sam.prune.load_pruned),
  train_log.jsonl (loss per epoch) and results.json (scores before/after retraining).

STATUS: work in progress. Tested on random weights and fake photos only, not on the real model yet.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))  # so the scan script next to this one can be imported

from team_sam.data import COCO_ROOT, load_splits
from team_sam.model import load_sam
from team_sam.prune import (apply_spec, calibrate, count_params, encoder_macs, group_blocks, parse_spec,
                            prune_sequential, recalibrate_bn)

from sensitivity_scan import evaluate, load_eval_set  # same scoring as the scan


# The training photos. Labels are not needed: the teacher provides the targets.
class TrainImages(torch.utils.data.Dataset):
    def __init__(self, paths, transform, flip=True):
        self.paths, self.transform, self.flip = paths, transform, flip

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rgb = cv2.cvtColor(cv2.imread(str(self.paths[i])), cv2.COLOR_BGR2RGB)
        if self.flip and np.random.rand() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1])  # flip before resize + pad, so padding stays bottom/right
        return self.transform(rgb)  # same resize, normalize and pad as the predictor uses


def train_paths(limit=None):
    ids = load_splits()["train2017"][:limit]
    paths = [COCO_ROOT / "train2017" / f"{i:012d}.jpg" for i in ids]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} training photos missing (e.g. {missing[0]}). Run: bash scripts/setup_assets.sh --train"
        )
    return paths


def val_inputs(sam, items, n=20):
    """A few val photos, used to check the copying error after each epoch (not used for training)."""
    return [sam.transform(rgb) for _, rgb, _ in items[:n]]


def freeze_batchnorm(module):
    # Keep BatchNorm's stored averages fixed. With small batches, updating them would add noise.
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


@torch.no_grad()
def val_loss(teacher, student, inputs, device):
    student.image_encoder.eval()
    losses = []
    for x in inputs:
        x = x.unsqueeze(0).to(device)
        losses.append(F.mse_loss(student.image_encoder(x), teacher.image_encoder(x)).item())
    return float(np.mean(losses))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prune", nargs="+", required=True, help="parts to cut, e.g. stage4:0.5 neck:0.25")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5, help="1e-4 made the neck worse (results/pruning/NOTES.md)")
    ap.add_argument("--limit-train", type=int, default=None, help="use only the first N training photos")
    ap.add_argument("--eval-limit", type=int, default=100, help="val photos for scoring (same as the scan)")
    ap.add_argument("--skip-eval-before", action="store_true", help="skip scoring the cut model before retraining")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--importance", choices=["weight", "activation"], default="weight",
                    help="how to pick channels to cut (see team_sam/prune.py calibrate)")
    ap.add_argument("--bn-recal", type=int, default=0,
                    help="after cutting, recompute BatchNorm averages in the cut blocks on N training photos (e.g. 64)")
    ap.add_argument("--bn-recal-scope", choices=["block", "output"], default="output",
                    help="with --bn-recal: every BatchNorm in the cut blocks, or only the one after the reader layer")
    ap.add_argument("--bias-correct", action="store_true",
                    help="after cutting, add back the average of the removed channels (no training needed)")
    ap.add_argument("--reconstruct", action="store_true",
                    help="refit each cut block's reader on the kept channels by least squares (includes --bias-correct)")
    ap.add_argument("--calib-photos", type=int, default=None, help="training photos used to measure channels (64 with --reconstruct)")
    ap.add_argument("--sequential", action="store_true",
                    help="cut blocks one at a time, measuring each after the earlier cuts (needs --bias-correct or activation)")
    ap.add_argument("--train-scope", choices=["encoder", "cut"], default="cut",
                    help="encoder = train the whole encoder. cut = train only the cut blocks, the rest stays exactly as it was")
    ap.add_argument("--amp", action="store_true", help="half precision (faster, but overflowed to nan on a T4)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "finetune")
    args = ap.parse_args()

    spec = parse_spec(args.prune)
    if args.reconstruct:
        args.bias_correct = True
    if args.calib_photos is None:
        args.calib_photos = 64 if args.reconstruct else 16  # reconstruction needs more samples (stage 4: 3072 channels)
    name = "_".join(f"{g}-{int(round(r * 100))}" for g, r in spec.items())  # e.g. stage4-50_neck-25
    if args.importance == "activation":
        name += "_act"
    if args.reconstruct:
        name += "_rc"
    elif args.bias_correct:
        name += "_bc"
    if args.sequential:
        name += "_seq"
    if args.bn_recal:
        name += "_bn" + ("out" if args.bn_recal_scope == "output" else "")
    name += f"_{args.train_scope}_lr{args.lr:g}"
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    dev = args.device
    use_amp = args.amp and dev.startswith("cuda")

    # Teacher = original model. Student = a copy with the chosen parts cut.
    teacher = load_sam(weights=args.weights, device="cpu")
    student = copy.deepcopy(teacher)
    use_act = args.importance == "activation"
    if args.importance == "activation" or args.bias_correct:
        # Measure channel values on 16 training photos before cutting
        paths = train_paths(args.limit_train)[: args.calib_photos]
        calib = [teacher.transform(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)) for p in paths]
        if args.sequential:
            # one block at a time, each measured after the earlier cuts (on the GPU: one pass per block)
            prune_sequential(student.to(args.device), spec, calib, args.bias_correct, use_for_importance=use_act,
                             reconstruct=args.reconstruct)
            student = student.cpu()
        else:
            calibrate(student, calib, list(spec), use_for_importance=use_act, cov=args.reconstruct)
            apply_spec(student, spec, bias_correct=args.bias_correct, reconstruct=args.reconstruct)
    else:
        apply_spec(student, spec)
    info = {
        "spec": spec,
        "encoder_fp16_MB": count_params(student.image_encoder) * 2 / 2**20,
        "teacher_fp16_MB": count_params(teacher.image_encoder) * 2 / 2**20,
        "macs_removed_pct": 100 * (1 - encoder_macs(student) / encoder_macs(teacher)),
    }
    print(f"{name}: encoder {info['teacher_fp16_MB']:.1f} -> {info['encoder_fp16_MB']:.1f} MB, "
          f"MACs -{info['macs_removed_pct']:.1f}%", flush=True)
    teacher = teacher.to(dev).eval()
    student = student.to(dev)
    if args.bn_recal:
        # Fix stale BatchNorm averages in the cut blocks before scoring and retraining
        bn_paths = train_paths(args.limit_train)[: args.bn_recal]
        recalibrate_bn(student, [teacher.transform(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)) for p in bn_paths],
                       list(spec), scope=args.bn_recal_scope)
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Score before retraining (should match the scan if only one part is cut)
    items = load_eval_set(args.eval_limit)
    results = {"name": name, **info, "eval_limit": args.eval_limit}
    if not args.skip_eval_before:
        results["before"] = evaluate(student.eval(), items)
        print(f"before retraining: 1-click {results['before']['iou@1']:.3f}  box {results['before']['iou_box']:.3f}", flush=True)

    # Training setup: only the encoder learns. The decoder stays frozen.
    for p in student.parameters():
        p.requires_grad_(False)
    if args.train_scope == "cut":
        # Only the cut blocks learn. Everything else keeps the original weights.
        params = [p for g in spec for b in group_blocks(student, g) for p in b.parameters()]
    else:
        params = [p for p in student.image_encoder.parameters()]
    print(f"training {sum(p.numel() for p in params) / 1e6:.2f}M weights ({args.train_scope})", flush=True)
    for p in params:
        p.requires_grad_(True)
    loader = torch.utils.data.DataLoader(
        TrainImages(train_paths(args.limit_train), teacher.transform),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True, pin_memory=dev.startswith("cuda"),
    )
    steps = args.epochs * len(loader)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    # Cosine schedule: learning rate starts at --lr and slowly falls to 0 by the last step.
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / max(1, steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    vinputs = val_inputs(teacher, items)
    log = open(out / "train_log.jsonl", "w")
    v0 = val_loss(teacher, student, vinputs, dev)
    print(f"copying error on val photos before retraining: {v0:.5f}", flush=True)

    # The training loop: show photos to both models, nudge the student toward the teacher's answer.
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        student.image_encoder.train()
        freeze_batchnorm(student.image_encoder)
        total, n = 0.0, 0
        for x in loader:
            x = x.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                with torch.no_grad():
                    target = teacher.image_encoder(x)
                pred = student.image_encoder(x)
            loss = F.mse_loss(pred.float(), target.float())
            # Stop right away if the math blows up, instead of silently training nothing
            if not torch.isfinite(loss):
                raise FloatingPointError("loss is nan/inf. If you used --amp, run without it.")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, n = total + loss.item(), n + 1
        v = val_loss(teacher, student, vinputs, dev)
        row = {"epoch": epoch, "train_loss": total / max(1, n), "val_loss": v, "minutes": (time.time() - t0) / 60}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"epoch {epoch}/{args.epochs}  train {row['train_loss']:.5f}  val {v:.5f}  ({row['minutes']:.1f} min)", flush=True)

    # Score after retraining and save
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)
    results["after"] = evaluate(student, items)
    results["epochs"], results["train_photos"] = args.epochs, len(loader.dataset)
    torch.save({"spec": spec, "state_dict": student.state_dict(), "results": results}, out / "model.pt")
    (out / "results.json").write_text(json.dumps(results, indent=1))
    a = results["after"]
    print(f"after retraining:  1-click {a['iou@1']:.3f}  3-click {a['iou@3']:.3f}  5-click {a['iou@5']:.3f}  box {a['iou_box']:.3f}")
    print(f"saved {out / 'model.pt'}")


if __name__ == "__main__":
    main()
