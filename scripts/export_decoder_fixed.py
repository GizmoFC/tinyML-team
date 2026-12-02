"""Export the mask decoder for a fixed number of prompt points, so the iPhone can run it on the GPU.

[Concept] Why ?
  On an iPhone 17 Pro Max the stock decoder takes about 93 ms and runs entirely on the CPU. That is
  five times longer than the encoder (18 ms on the GPU), so the decoder decides how long a tap takes.
  Xcode's report shows the cause: the stock decoder accepts 1 to 16 points, and the operations that
  handle a changing size ("shape" and "tile") are not supported on the GPU.

  This script exports the same decoder for a fixed number of points, one file per number. The weights
  and the arithmetic are unchanged. Measured on the phone: the 2-point file runs on the GPU in about
  3 ms (results/iphone_timing/).

Which file does the app use ?
  Count the points it passes to the decoder. A tap is 1 point and a box is 2 (its corners). With no
  box, add the padding point (0, 0, -1), as before.
    one tap -> 2      two taps -> 3      three taps -> 4
    a box   -> 2      a box + one tap -> 3
  Load L0_decoder_fp16_fixed<that number>.mlpackage. Inputs and outputs are the same as the stock decoder.

Technical Details:
  The only code difference from export_coreml.Decoder is in how the labels meet the point embeddings:
  the stock version expands the labels to the embedding's size (expand_as, which becomes shape + tile),
  this one lets them broadcast. Both give the same numbers. The script checks that in PyTorch, then
  checks each converted model against PyTorch on real image embeddings (needs macOS).

Outputs: coreml/L0_decoder_fp16_fixed<N>.mlpackage, and a copy in coreml/iphone_timing/ for Xcode.

Usage:
  python scripts/export_decoder_fixed.py                      # 2 points: one tap, or one box
  python scripts/export_decoder_fixed.py --points 2 3 4 5 6   # every case up to five taps
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "export"))
sys.path.insert(0, str(REPO / "scripts"))

from team_sam.model import load_sam  # noqa: E402  (first: it makes the efficientvit code importable)

import coremltools as ct  # noqa: E402
import export_coreml as ex  # noqa: E402
from check_prune_exact import load_inputs  # noqa: E402  (benchmark photos, resized and normalized)


class FixedDecoder(ex.Decoder):
    """export_coreml.Decoder without expand_as. Same output, no size-dependent operations."""

    def _embed_points(self, coords: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        pe = self.sam.prompt_encoder
        coords = (coords + 0.5) / self.img_size
        emb = pe.pe_layer._pe_encoding(coords)
        labels = labels.unsqueeze(-1)  # (1, N, 1): broadcasts over the embedding's channels
        emb = emb * (labels != -1)
        emb = emb + pe.not_a_point_embed.weight * (labels == -1)
        for i in range(pe.num_point_embeddings):
            emb = emb + pe.point_embeddings[i].weight * (labels == i)
        return emb


def example_prompt(n: int, seed: int, box: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """A test prompt with n points at random places, in the 1024 frame.

    box=False: n - 1 positive taps plus the padding point (0, 0, -1).
    box=True:  a box (two corners, labels 2 and 3) plus n - 2 positive taps, no padding point.
    """
    g = torch.Generator().manual_seed(seed)
    coords = torch.randint(100, 900, (1, n, 2), generator=g).float()
    if box:
        top_left = torch.minimum(coords[0, 0], coords[0, 1]).clone()
        bottom_right = torch.maximum(coords[0, 0], coords[0, 1]).clone()
        coords[0, 0], coords[0, 1] = top_left, bottom_right
        labels = torch.tensor([[2.0, 3.0] + [1.0] * (n - 2)])
    else:
        coords[0, -1] = 0.0
        labels = torch.tensor([[1.0] * (n - 1) + [-1.0]])
    return coords, labels


def export_one(n: int, stock, fixed, embeddings: torch.Tensor, out: Path) -> None:
    """Export, check and copy the decoder for exactly n points."""
    print(f"\n--- {n} points ---")

    # 1. The rewrite must not change PyTorch's answer.
    worst = 0.0
    with torch.no_grad():
        for box in (False, True):  # taps + padding, then a box + taps
            for i in range(len(embeddings)):
                coords, labels = example_prompt(n, seed=i, box=box)
                a_masks, a_iou = stock(embeddings[i : i + 1], coords, labels)
                b_masks, b_iou = fixed(embeddings[i : i + 1], coords, labels)
                worst = max(worst, float((a_masks - b_masks).abs().max()), float((a_iou - b_iou).abs().max()))
    print(f"PyTorch: fixed decoder vs stock decoder, largest difference = {worst:.2e} (should be about 0)")

    # 2. Convert with fixed input sizes.
    coords, labels = example_prompt(n, seed=0)
    traced = torch.jit.trace(fixed, (embeddings[:1], coords, labels))
    ml = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="image_embeddings", shape=(1, 256, 64, 64)),
            ct.TensorType(name="point_coords", shape=(1, n, 2)),
            ct.TensorType(name="point_labels", shape=(1, n)),
        ],
        outputs=[ct.TensorType(name="low_res_masks"), ct.TensorType(name="iou_predictions")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
    )
    ml.short_description = f"EfficientViT-SAM prompt encoder + mask decoder, fixed to {n} points. Coordinates in 1024 frame."
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"L0_decoder_fp16_fixed{n}.mlpackage"
    if path.exists():
        shutil.rmtree(path)
    ml.save(str(path))
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20
    print(f"saved {path} ({size:.1f} MB)")

    # 3. The converted model against PyTorch, on the Mac's CPU + GPU.
    try:
        runner = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_GPU)
        agree, iou_diff = [], 0.0
        with torch.no_grad():
            for box in (False, True):  # taps + padding, then a box + taps
                for i in range(len(embeddings)):
                    coords, labels = example_prompt(n, seed=i, box=box)
                    want_masks, want_iou = stock(embeddings[i : i + 1], coords, labels)
                    got = runner.predict({"image_embeddings": embeddings[i : i + 1].numpy(),
                                          "point_coords": coords.numpy(), "point_labels": labels.numpy()})
                    got_masks = np.asarray(got["low_res_masks"], dtype=np.float32)
                    agree.append(float(np.mean((got_masks > 0) == (want_masks.numpy() > 0))))
                    iou_diff = max(iou_diff, float(np.abs(np.asarray(got["iou_predictions"]) - want_iou.numpy()).max()))
        print(f"Core ML (FP16, CPU + GPU) vs PyTorch on {len(agree)} prompts (taps and boxes, {len(embeddings)} photos): "
              f"masks agree on {100 * min(agree):.2f}% of pixels at worst; largest difference in predicted IoU = {iou_diff:.4f}")
    except Exception as e:  # Linux has no Core ML runtime
        print(f"skipped the Core ML check ({type(e).__name__}: {e}). Run this on a Mac to check the converted model.")

    # 4. A copy for timing in Xcode.
    timing = out / "iphone_timing"
    if timing.is_dir():
        copy = timing / f"11_decoder_fixed{n}.mlpackage"
        if copy.exists():
            shutil.rmtree(copy)
        shutil.copytree(path, copy)
        print(f"copied to {copy} for timing in Xcode (compute units: CPU and GPU)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, nargs="+", default=[2],
                    help="number of points including the padding point; several numbers export several files")
    ap.add_argument("--out", type=Path, default=REPO / "coreml")
    ap.add_argument("--photos", type=int, default=3, help="benchmark photos used for the check")
    args = ap.parse_args()
    if min(args.points) < 2:
        raise SystemExit("--points must be at least 2 (one tap plus the padding point)")

    torch.manual_seed(0)
    sam = load_sam()
    stock, fixed = ex.Decoder(sam).eval(), FixedDecoder(sam).eval()
    with torch.no_grad():
        embeddings = sam.image_encoder(load_inputs(args.photos))  # real image embeddings, (photos, 256, 64, 64)
    for n in sorted(set(args.points)):
        export_one(n, stock, fixed, embeddings, args.out)


if __name__ == "__main__":
    main()
