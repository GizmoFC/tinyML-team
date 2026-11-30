"""Check that channel pruning (team_sam/prune.py) removes exactly the channels it says it removes.

[Concept] How does it work ?
  For each part of the encoder, build two models from the same original:
    masked: nothing is removed, but the reader's weights for the unwanted hidden channels are set to 0
    pruned: the real thing, cut with prune_group
  If the pruning code is right, both give the same image embedding (up to float rounding), because a
  hidden channel that nobody reads is the same as a hidden channel that is gone.
  It also reports how far the cut moves the embedding away from the original model's, before any
  retraining. That is a quick, photo-level preview of the sensitivity scan.

Outputs: a printed table and data/diag/prune_exact.csv (git-ignored). Takes about a minute on a CPU.

Usage:
  python scripts/check_prune_exact.py                 # 25% cut
  python scripts/check_prune_exact.py --ratio 0.5
"""

from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from team_sam.model import load_sam  # noqa: E402
from team_sam.prune import GROUPS, _keep_count, _mid_convs, group_blocks, prune_group  # noqa: E402

MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)


def load_inputs(n: int) -> torch.Tensor:
    """n benchmark photos as one normalized batch, resized and padded like the Core ML backend does."""
    folder = REPO / "ios" / "TEAMBench" / "BenchImages"
    paths = sorted(folder.glob("bench_*.jpg"), key=lambda p: int(p.stem.split("_")[1]))[:n]
    if not paths:
        raise FileNotFoundError(f"no bench_*.jpg photos in {folder}")
    batch = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = 512 / max(w, h)
        canvas = Image.new("RGB", (512, 512), (124, 116, 104))
        canvas.paste(im.resize((int(w * s + 0.5), int(h * s + 0.5)), Image.BILINEAR), (0, 0))
        batch.append(torch.from_numpy(np.asarray(canvas, dtype=np.float32).copy()).permute(2, 0, 1))
    return (torch.stack(batch) - MEAN) / STD


@torch.no_grad()
def mask_group(sam, group: str, ratio: float) -> int:
    """Zero the reader's weights for the hidden channels prune_block would remove. Returns channels zeroed."""
    zeroed = 0
    for block in group_blocks(sam, group):
        prod, _dw, cons = _mid_convs(block)
        mid = prod.conv.out_channels
        keep = _keep_count(mid, ratio)
        if keep >= mid:
            continue
        # same ranking as prune_block
        importance = cons.conv.weight.detach().float().pow(2).sum(dim=(0, 2, 3)).sqrt()
        drop = torch.argsort(importance, descending=True)[keep:]
        cons.conv.weight[:, drop] = 0
        zeroed += len(drop)
    return zeroed


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, default=0.25, help="share of hidden channels to cut")
    ap.add_argument("--photos", type=int, default=4)
    ap.add_argument("--out", type=Path, default=REPO / "data" / "diag" / "prune_exact.csv")
    args = ap.parse_args()

    sam = load_sam()
    x = load_inputs(args.photos)
    ref = sam.image_encoder(x)
    rows = []
    print(f"cut = {args.ratio:.1%} of each block's hidden channels, {len(x)} photos\n")
    print(f"{'part':8s}{'channels cut':>14s}{'pruned vs masked':>19s}{'verdict':>10s}{'change vs original':>21s}{'cosine':>9s}")
    for group in GROUPS:
        masked, pruned = copy.deepcopy(sam), copy.deepcopy(sam)
        zeroed = mask_group(masked, group, args.ratio)
        cut = sum(before - after for before, after in prune_group(pruned, group, args.ratio))
        a, b = masked.image_encoder(x), pruned.image_encoder(x)
        exact = float((a - b).abs().max() / (a.abs().max() + 1e-12))  # should be about 1e-6
        change = float((b - ref).norm() / ref.norm())  # how far the cut moves the embedding
        cosine = float(torch.nn.functional.cosine_similarity(b.flatten(), ref.flatten(), dim=0))
        ok = exact < 1e-3 and zeroed == cut
        rows.append({"part": group, "ratio": args.ratio, "channels_cut": cut, "channels_masked": zeroed,
                     "pruned_vs_masked_max_rel_diff": exact, "exact": ok,
                     "embedding_change_rel": change, "embedding_cosine": cosine})
        print(f"{group:8s}{cut:14d}{exact:19.2e}{'exact' if ok else 'MISMATCH':>10s}{change:21.3f}{cosine:9.4f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r["part"] for r in rows if not r["exact"]]
    print("\nAll parts exact: the cut does what it says." if not bad else f"\nMISMATCH in: {bad}. The pruning code needs a look.")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
