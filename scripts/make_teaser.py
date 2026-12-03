"""Poster teaser: COCO photos with every object masked by our model, side by side in one strip.

Each object is prompted with its COCO box, the model returns a mask, and the masks are drawn
in different colors. With --pruned the masks come from our pruned encoder.

Step 1, pick photos. Saves a numbered contact sheet of good candidates, plus a default strip of the first 4:
  python scripts/make_teaser.py --pick --pruned results/final_pruning/models/stage4-50_stage3-25_neck-25.pt
Step 2, make the strip from the ids you liked (left to right):
  python scripts/make_teaser.py --ids 139 785 1000 --pruned results/final_pruning/models/stage4-50_stage3-25_neck-25.pt

Output: results/poster/teaser.png (or --out). The script also prints each photo's Flickr
license, for the "Photo: COCO" credit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, so team_sam imports

import cv2
import numpy as np

from team_sam.data import eligible_instances, image_path, load_coco

# Bright, distinct mask colors (RGB). MIT bright red and yellow first.
COLORS = [(255, 20, 35), (255, 235, 0), (0, 174, 239), (43, 182, 115), (255, 140, 0), (186, 85, 211)]
TILE_W, TILE_H = 800, 600  # every photo is center-cropped to 4:3 and resized to this
GAP = 16                   # white gap between photos, in pixels
MAX_OBJECTS = 6


def load_segmenter(pruned: str | None, device: str):
    from team_sam.evaluate import TorchSegmenter
    from team_sam.model import EfficientViTSamPredictor, load_sam

    if pruned:
        from team_sam.prune import load_pruned
        sam = load_pruned(pruned, device=device)
    else:
        sam = load_sam(device=device)
    return TorchSegmenter(EfficientViTSamPredictor(sam))


def objects_to_show(coco, image_id: int):
    """Largest medium/large objects of the photo, biggest first."""
    inst = [i for i in eligible_instances(coco, image_id) if i.area_bucket != "small"]
    inst.sort(key=lambda i: -int(i.mask.sum()))
    return inst[:MAX_OBJECTS]


def is_good_candidate(coco, image_id: int) -> bool:
    """3-6 clear objects of at least 3 kinds, covering 20-70% of the photo."""
    info = coco.loadImgs([image_id])[0]
    if info["width"] < info["height"]:  # landscape photos fit the strip better
        return False
    inst = objects_to_show(coco, image_id)
    if not 3 <= len(inst) <= MAX_OBJECTS or len({i.category_id for i in inst}) < 3:
        return False
    covered = np.logical_or.reduce([i.mask for i in inst]).mean()
    return 0.2 <= covered <= 0.7


def render(seg, coco, image_id: int) -> np.ndarray:
    """The photo with each object's predicted mask drawn on it (RGB, TILE_H x TILE_W)."""
    rgb = cv2.cvtColor(cv2.imread(str(image_path(coco, image_id))), cv2.COLOR_BGR2RGB)
    seg.set_image(rgb)
    out = rgb.astype(np.float32)
    edges = np.zeros(rgb.shape[:2], dtype=np.uint8)
    edge_color = np.zeros_like(rgb)
    for k, inst in enumerate(objects_to_show(coco, image_id)):
        masks, _ = seg.predict(box=inst.box_xyxy, multimask=False)
        m = masks[0].astype(bool)
        color = np.array(COLORS[k % len(COLORS)], dtype=np.float32)
        out[m] = 0.45 * out[m] + 0.55 * color
        contour = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
        edges[contour] = 1
        edge_color[contour] = COLORS[k % len(COLORS)]
    out[edges > 0] = edge_color[edges > 0]
    return crop_resize(out.clip(0, 255).astype(np.uint8))


def crop_resize(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    target = TILE_W / TILE_H
    if w / h > target:
        nw = int(h * target)
        img = img[:, (w - nw) // 2:(w - nw) // 2 + nw]
    else:
        nh = int(w / target)
        img = img[(h - nh) // 2:(h - nh) // 2 + nh]
    return cv2.resize(img, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)


def strip(tiles: list[np.ndarray], cols: int | None = None, labels: list[str] | None = None) -> np.ndarray:
    cols = cols or len(tiles)
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * TILE_H + (rows - 1) * GAP, cols * TILE_W + (cols - 1) * GAP, 3), 255, np.uint8)
    for n, t in enumerate(tiles):
        r, c = divmod(n, cols)
        y, x = r * (TILE_H + GAP), c * (TILE_W + GAP)
        sheet[y:y + TILE_H, x:x + TILE_W] = t
        if labels:
            cv2.rectangle(sheet, (x, y), (x + 170, y + 56), (255, 255, 255), -1)
            cv2.putText(sheet, labels[n], (x + 10, y + 42), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    return sheet


def credit(coco, image_id: int) -> str:
    info = coco.loadImgs([image_id])[0]
    lic = {l["id"]: l["name"] for l in coco.dataset.get("licenses", [])}.get(info.get("license"), "?")
    return f"{image_id}: {lic}, {info.get('flickr_url', info.get('coco_url', ''))}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pick", action="store_true", help="save a contact sheet of candidate photos")
    ap.add_argument("--ids", type=int, nargs="+", help="COCO image ids for the strip, left to right")
    ap.add_argument("--pruned", help="pruned model .pt (default: stock L0)")
    ap.add_argument("--n", type=int, default=24, help="number of candidates with --pick")
    ap.add_argument("--seed", type=int, default=0, help="change to see different candidates")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if not args.pick and not args.ids:
        ap.error("use --pick first, then --ids")

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    coco = load_coco("val2017")
    seg = load_segmenter(args.pruned, device)
    out_dir = Path("results/poster")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.pick:
        ids = coco.getImgIds()
        np.random.default_rng(args.seed).shuffle(ids)
        picked = []
        for i in ids:
            if is_good_candidate(coco, i):
                picked.append(i)
                if len(picked) == args.n:
                    break
        tiles = [render(seg, coco, i) for i in picked]
        sheet = strip(tiles, cols=6, labels=[str(i) for i in picked])
        out = args.out or out_dir / "teaser_candidates.png"
        cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print(f"saved {out}. Candidate ids: {' '.join(map(str, picked))}")
        print("Also saving a default strip from the first 4. To choose your own, run again with --ids")
        args.ids = picked[:4]
        tiles = tiles[:4]
    else:
        tiles = [render(seg, coco, i) for i in args.ids]
    out = args.out or out_dir / "teaser.png"
    cv2.imwrite(str(out), cv2.cvtColor(strip(tiles), cv2.COLOR_RGB2BGR))
    print(f"saved {out}")
    print("Photo credits (COCO / Flickr):")
    for i in args.ids:
        print("  " + credit(coco, i))


if __name__ == "__main__":
    main()
