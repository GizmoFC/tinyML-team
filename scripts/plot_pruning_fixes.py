"""Bar chart of how much 1 click accuracy each pruning cut loses, the one on the poster.

Three bars per cut: the plain cut, the cut with bias correction, and the cut with the
least-squares refit. No retraining anywhere. Writes results/pruning_fixes.png.

The numbers are  from results/pruning/NOTES.md on the sensitivity scan branch
plain cut = table 1 (first 100 val photos), the two fixes = tables 4 and 5 (first 30).

Usage:
  python scripts/plot_pruning_fixes.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"
CUTS = ["Stage 3\n25% cut", "Stage 4\n50% cut", "Neck\n25% cut"]  # the three cuts in our pruned model
# name in the legend, 1 click mIoU lost for each cut above, bar colour
STEPS = [("plain cut", [52.1, 51.6, 5.8], "#C9CED3"),
         ("+ bias correction", [9.1, 10.6, 3.4], "#8B959E"),
         ("+ least-squares refit", [0.4, 0.1, 3.1], "#2A78D6")]
BAR_WIDTH = 0.27
TOP_LOSS = 65  # top of the y axis, leaves room for the numbers


def main() -> None:
    plt.rcParams["font.size"] = 14
    fig, ax = plt.subplots(figsize=(6.9, 3.95))
    for step, (name, lost, colour) in enumerate(STEPS):
        places = [cut + (step - 1) * BAR_WIDTH for cut in range(len(CUTS))]  # side by side around each cut
        bars = ax.bar(places, lost, width=BAR_WIDTH, color=colour, label=name)
        ax.bar_label(bars, fmt="%g", padding=2, fontsize=11)
    ax.set_xticks(range(len(CUTS)), CUTS)
    ax.set_ylabel("1-click mIoU lost")
    ax.set_ylim(0, TOP_LOSS)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=12)
    ax.set_title("No retraining. 100 photos (plain cut), 30 (fixes)", fontsize=12)
    fig.tight_layout()

    out = RESULTS / "pruning_fixes.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
