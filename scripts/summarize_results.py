"""Print one table of the accuracy results, and how far each model is from its baseline.

Reads the score files that team_sam.evaluate writes, one line per object. A model is compared with
its baseline on the objects both have scored. The 95% interval of that difference comes from
resampling photos, keeping all the objects of a photo together.

Usage:
  python scripts/summarize_results.py                           # reads results/, writes results/summary.txt
  python scripts/summarize_results.py --results results/quick   # after ./run_all.sh --quick
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PRUNED = "stage4-50_stage3-25_neck-25"  # our pruned encoder, named after its cuts
VAL_BASELINE = "fp16_coreml_val_CPU_AND_GPU"
TEST_BASELINE = "test/stock_fp16"
# section title, then (label, score file without ".jsonl", baseline file or None)
SECTIONS = [
    ("val: 16-bit Core ML. Change is against the original PyTorch model", [
        ("PyTorch original", "fp32_torch_val", None),
        ("Core ML 16-bit, CPU + GPU", VAL_BASELINE, "fp32_torch_val"),
        ("Core ML 16-bit, CPU only", "fp16_coreml_val_CPU_ONLY", "fp32_torch_val"),
        ("Core ML 16-bit, all chips", "fp16_coreml_val_ALL", "fp32_torch_val"),
    ]),
    ("val: compressed encoders. Change is against 16-bit Core ML on CPU + GPU", [
        ("stock, 8-bit weights", "quant_sensitivity/validation_100img/w8_default_keep_proj3_proj4", VAL_BASELINE),
        ("pruned, 16-bit", f"pruned_coreml/{PRUNED}_fp16", VAL_BASELINE),
        ("pruned, 8-bit weights", f"pruned_coreml/{PRUNED}_w8", VAL_BASELINE),
    ]),
    ("test, the held-out photos. Change is against the stock 16-bit encoder", [
        ("stock, 16-bit", TEST_BASELINE, None),
        ("stock, 8-bit weights", "test/stock_w8", TEST_BASELINE),
        ("pruned, 16-bit", "test/pruned_fp16", TEST_BASELINE),
        ("pruned, 8-bit weights", "test/pruned_w8", TEST_BASELINE),
    ]),
]
PROMPTS = ("iou@1", "iou@3", "iou@5", "iou_box")  # 1 click, 3 clicks, 5 clicks, box
RESAMPLES = 2000
SEED = 0


def load(path: Path) -> dict[int, dict]:
    """The rows of one score file, by object id. Empty if the file does not exist."""
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {row["ann_id"]: row for row in rows}


def change(model: dict[int, dict], baseline: dict[int, dict], prompt: str = "iou@1") -> tuple[float, float, float, int]:
    """How much `model` gains over `baseline` on the objects both scored, in mIoU points.

    Returns (change, low end and high end of its 95% interval, number of objects compared).
    Requires at least one object in common.
    """
    common = sorted(set(model) & set(baseline))
    gain = np.array([model[i][prompt] - baseline[i][prompt] for i in common])
    photo = np.unique([model[i]["image_id"] for i in common], return_inverse=True)[1]
    total = np.bincount(photo, weights=gain)  # per photo: summed gain, and number of objects
    count = np.bincount(photo)
    picks = np.random.default_rng(SEED).integers(0, len(count), size=(RESAMPLES, len(count)))
    resampled = total[picks].sum(axis=1) / count[picks].sum(axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return 100 * gain.mean(), 100 * low, 100 * high, len(common)


def line(label: str, model: dict[int, dict], baseline: dict[int, dict] | None) -> str:
    """One row of the table. Requires `model` to have at least one object."""
    scores = " / ".join(f"{100 * np.mean([row[p] for row in model.values()]):4.1f}" for p in PROMPTS)
    photos = len({row["image_id"] for row in model.values()})
    text = f"  {label:28s}{scores}   {photos:4d} photos, {len(model):4d} objects"
    if baseline:
        gain, low, high, compared = change(model, baseline)
        text += f"   change {gain:+5.1f} ({low:+.1f} to {high:+.1f})"
        if compared < len(model):
            text += f" on the {compared} objects both scored"
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=REPO / "results", help="folder with the score files")
    args = ap.parse_args()

    out = ["Accuracy: mIoU in %, as 1 click / 3 clicks / 5 clicks / box.",
           "Change: 1-click mIoU against the baseline on the same objects, with a 95% interval from",
           "resampling photos."]
    for title, rows in SECTIONS:
        lines = [line(label, load(args.results / f"{name}.jsonl"),
                      load(args.results / f"{baseline}.jsonl") if baseline else None)
                 for label, name, baseline in rows if load(args.results / f"{name}.jsonl")]
        if lines:
            out += ["", title] + lines
    text = "\n".join(out) + "\n"
    (args.results / "summary.txt").write_text(text)
    print(text + f"\nwrote {args.results / 'summary.txt'}")


if __name__ == "__main__":
    main()
