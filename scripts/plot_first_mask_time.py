"""Bar chart of the time to the first mask on the iPhone, the one on the poster.

Reads results/iphone_timing/summary.csv (medians from Xcode's reports, iPhone 17 Pro Max,
CPU + GPU) and writes results/first_mask_time.png.

Usage:
  python scripts/plot_first_mask_time.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"
# label under the bar, report of its encoder, report of its decoder
BARS = [("Stock", "1_baseline_cpu_gpu", "4_decoder_cpu_gpu"),
        ("Fixed-size\ndecoder", "1_baseline_cpu_gpu", "11_decoder_fixed2_cpu_gpu"),
        ("+ pruned 8-bit\nencoder", "3_pruned_8bit_cpu_gpu", "11_decoder_fixed2_cpu_gpu")]
ENCODER_COLOUR, DECODER_COLOUR = "#8B959E", "#750014"
TOP_TIME = 130  # top of the y axis in ms, leaves room for the numbers


def median_ms() -> dict[str, float]:
    """Median prediction time in ms of each report in results/iphone_timing/summary.csv, by report name."""
    with open(RESULTS / "iphone_timing" / "summary.csv", newline="") as f:
        return {row["report"].removesuffix(".mlperf"): float(row["predict_ms_median"]) for row in csv.DictReader(f)}


def main() -> None:
    ms = median_ms()
    labels = [label for label, _, _ in BARS]
    encoder = [ms[report] for _, report, _ in BARS]
    decoder = [ms[report] for _, _, report in BARS]
    totals = [f"{e + d:.0f} ms" for e, d in zip(encoder, decoder)]

    plt.rcParams["font.size"] = 14
    fig, ax = plt.subplots(figsize=(6.9, 3.95))
    ax.bar(labels, encoder, color=ENCODER_COLOUR, width=0.6, label="encoder")
    top = ax.bar(labels, decoder, bottom=encoder, color=DECODER_COLOUR, width=0.6, label="decoder")
    ax.bar_label(top, labels=totals, padding=3, fontweight="bold")
    ax.set_ylabel("Time to first mask (ms)")
    ax.set_ylim(0, TOP_TIME)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("iPhone 17 Pro Max, median model time", fontsize=12)
    fig.tight_layout()

    out = RESULTS / "first_mask_time.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
