"""Bar chart of 8-bit sensitivity per encoder layer, the one on the poster.

Simplified version of plot_quant_sensitivity.py: only how far the encoder output moves when one layer
at a time is stored in 8 bits (1 - cosine, 20 val photos, Core ML CPU + GPU), in the same style as the
other poster graphs. Blue bars are the 10 layers export/quantize_coreml.py keeps in 16-bit.

Reads results/quant_sensitivity/layers.csv and writes results/quant_sensitivity/layer_sensitivity_poster.png.

Usage:
  python scripts/plot_quant_sensitivity_poster.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

D = Path(__file__).resolve().parent.parent / "results" / "quant_sensitivity"
KEPT_COLOUR, OTHER_COLOUR = "#2a78d6", "#8B959E"
# x-axis groups: label, parts in it (stages 0-2 are only 11 small layers, so they share a label)
GROUPS = [("stages 0-2", {"stage0", "stage1", "stage2"}), ("stage 3", {"stage3"}),
          ("stage 4", {"stage4"}), ("neck", {"neck"})]


def main() -> None:
    rows = list(csv.DictReader(open(D / "layers.csv")))
    change = [1 - float(r["emb_cosine"]) for r in rows]
    kept = [r["kept_fp16_by_default"] == "True" for r in rows]

    plt.rcParams["font.size"] = 14
    fig, ax = plt.subplots(figsize=(6.9, 3.95))
    ax.bar(range(len(rows)), change, width=0.8, color=[KEPT_COLOUR if k else OTHER_COLOUR for k in kept])
    for i, (c, k) in enumerate(zip(change, kept)):  # name each kept layer above its bar
        if k:
            ax.text(i, c + 0.001, f"L{rows[i]['index']}", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, 0.08)  # room above the tallest bar for its label and the legend

    ticks, labels = [], []
    for label, parts in GROUPS:
        idx = [i for i, r in enumerate(rows) if r["part"] in parts]
        ticks.append((idx[0] + idx[-1]) / 2)
        labels.append(label)
        if idx[0] > 0:
            ax.axvline(idx[0] - 0.5, color="#D5D8DC", linewidth=1, zorder=0)
    ax.set_xticks(ticks, labels)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.8, len(rows) - 0.2)

    ax.set_ylabel("Output change\n(1 - cosine)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(color=KEPT_COLOUR, label=f"kept 16-bit ({sum(kept)} layers)"),
                       Patch(color=OTHER_COLOUR, label="stored in 8 bits")], frameon=False)
    ax.set_title("8-bit weights in one layer at a time, 69 layers", fontsize=12)
    fig.tight_layout()

    out = D / "layer_sensitivity_poster.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
