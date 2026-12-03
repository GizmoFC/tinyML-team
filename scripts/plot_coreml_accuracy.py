"""Bar chart of 1-click accuracy for each chip setting, the one on the poster.

Reads four summary files in results/ (16-bit Core ML on a Mac, all 500 val photos) and writes
results/coreml_accuracy.png.

Usage:
  python scripts/plot_coreml_accuracy.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"
# label under the bar, summary file, bar colour
BARS = [("CPU + GPU", "fp16_coreml_val_CPU_AND_GPU", "#2A78D6"),
        ("CPU only", "fp16_coreml_val_CPU_ONLY", "#8B959E"),
        ("Neural Engine\nallowed", "fp16_coreml_val_ALL", "#C9CED3")]
ORIGINAL = "fp32_torch_val"  # the PyTorch model, drawn as a dashed line
TOP_SCORE = 75 # top of the y axis, leaves room for the numbers


def score(name: str) -> float:
    """1-click mIoU in %, from results/<name>.summary.json."""
    return 100 * json.loads((RESULTS / f"{name}.summary.json").read_text())["iou@1"]


def main() -> None:
    labels = [label for label, _, _ in BARS]
    scores = [score(name) for _, name, _ in BARS]
    colours = [colour for _, _, colour in BARS]
    original = score(ORIGINAL)

    plt.rcParams["font.size"] = 14
    fig, ax = plt.subplots(figsize=(6.9, 3.95))
    bars = ax.bar(labels, scores, color=colours, width=0.6)
    ax.bar_label(bars, fmt="%.1f", padding=3, fontweight="bold")
    ax.axhline(original, color="black", linestyle="--")
    ax.text(len(BARS) - 0.55, original + 2, f"PyTorch {original:.1f}", ha="right")
    ax.set_ylabel("1-click mIoU")
    ax.set_ylim(0, TOP_SCORE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("16-bit Core ML encoder on a Mac, 500 photos", fontsize=12)
    fig.tight_layout()

    out = RESULTS / "coreml_accuracy.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
