"""Figure for the 8-bit sensitivity scan: one bar per encoder conv layer, in model order.

Reads results/quant_sensitivity/layers.csv (from scripts/quant_sensitivity_scan.py) and writes
results/quant_sensitivity/layer_sensitivity.svg. Plain SVG, no plotting library needed.
Top panel: how far the encoder output moves (1 - cosine similarity). Bottom panel: 1-click mIoU drop.
Highlighted bars are the 10 layers export/quantize_coreml.py keeps in FP16 by default.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
D = REPO / "results" / "quant_sensitivity"

KEPT, OTHER = "#2a78d6", "#b9b8b2"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb"
W, LEFT, RIGHT = 980, 78, 24
PANEL_H, TOP = 190, 92


def nice_max(v: float) -> tuple[float, float]:
    step = 10 ** math.floor(math.log10(v / 4))
    for m in (1, 2, 2.5, 5, 10):
        if v / (m * step) <= 5:
            return m * step * math.ceil(v / (m * step)), m * step
    return v, v / 4


def main() -> None:
    rows = list(csv.DictReader(open(D / "layers.csv")))
    n = len(rows)
    pw = W - LEFT - RIGHT
    slot = pw / n
    bw = max(2.0, slot - 3)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {TOP + 2 * PANEL_H + 150}" '
           f'font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="100%" height="100%" fill="{SURFACE}"/>',
           f'<text x="{LEFT}" y="30" font-size="18" font-weight="600" fill="{INK}">'
           f'8-bit sensitivity of each EfficientViT-SAM-L0 encoder layer</text>',
           f'<text x="{LEFT}" y="52" font-size="12.5" fill="{INK2}">Only that one layer quantized '
           f'(int8 per-channel, weight-only); everything else FP16. 20 COCO val images (114 objects), '
           f'Core ML CPU+GPU.</text>',
           f'<rect x="{LEFT}" y="66" width="12" height="12" rx="2" fill="{KEPT}"/>'
           f'<text x="{LEFT + 18}" y="76.5" font-size="12.5" fill="{INK}">kept FP16 by default '
           f'(block output 1x1 convs, stages 3-4)</text>'
           f'<rect x="{LEFT + 400}" y="66" width="12" height="12" rx="2" fill="{OTHER}"/>'
           f'<text x="{LEFT + 418}" y="76.5" font-size="12.5" fill="{INK}">quantized to 8 bits by default</text>']

    panels = [
        ("Encoder output change (1 - cosine)", [1 - float(r["emb_cosine"]) for r in rows], "{:.2f}"),
        ("1-click mIoU drop (points)", [float(r["drop_iou@1"]) for r in rows], "{:g}"),
    ]
    for p, (title, vals, fmt) in enumerate(panels):
        y0 = TOP + p * (PANEL_H + 40) + 22
        lo = min(0.0, min(vals))
        hi, step = nice_max(max(vals))
        lo = -step * math.ceil(-lo / step) if lo < 0 else 0.0
        h = PANEL_H - 22

        def y(v):
            return y0 + h * (hi - v) / (hi - lo)

        out.append(f'<text x="{LEFT}" y="{y0 - 10}" font-size="13" font-weight="600" fill="{INK}">{title}</text>')
        t = lo
        while t <= hi + 1e-9:
            out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(t):.1f}" y2="{y(t):.1f}" '
                       f'stroke="{INK2 if abs(t) < 1e-12 else GRID}" stroke-width="1"/>')
            out.append(f'<text x="{LEFT - 8}" y="{y(t) + 4:.1f}" font-size="11" fill="{INK2}" '
                       f'text-anchor="end">{fmt.format(round(t, 6))}</text>')
            t += step
        for i, (r, v) in enumerate(zip(rows, vals)):
            kept = r["kept_fp16_by_default"] == "True"
            x = LEFT + i * slot + (slot - bw) / 2
            top, bot = (y(v), y(0)) if v >= 0 else (y(0), y(v))
            hgt = max(bot - top, 0.8)
            tip = (f'L{r["index"]} {r["layer"]} ({r["shape"]}): 1-cos {1 - float(r["emb_cosine"]):.4f}, '
                   f'1-click drop {float(r["drop_iou@1"]):+.2f}')
            out.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{hgt:.1f}" rx="1.5" '
                       f'fill="{KEPT if kept else OTHER}"><title>{tip}</title></rect>')
        if p == 0:  # label the three largest by name
            for i in sorted(range(n), key=lambda i: -vals[i])[:3]:
                cx = LEFT + i * slot + slot / 2
                out.append(f'<text x="{cx:.1f}" y="{y(vals[i]) - 6:.1f}" font-size="11" fill="{INK}" '
                           f'text-anchor="middle">L{rows[i]["index"]}</text>')

    # part bands under the bottom panel
    yb = TOP + 2 * PANEL_H + 40 + 8
    start = 0
    for i in range(1, n + 1):
        if i == n or rows[i]["part"] != rows[start]["part"]:
            x1, x2 = LEFT + start * slot, LEFT + i * slot
            out.append(f'<line x1="{x1 + 1:.1f}" x2="{x2 - 1:.1f}" y1="{yb}" y2="{yb}" stroke="{INK2}" stroke-width="2"/>')
            out.append(f'<text x="{(x1 + x2) / 2:.1f}" y="{yb + 17}" font-size="12" fill="{INK}" '
                       f'text-anchor="middle">{rows[start]["part"]}</text>')
            out.append(f'<text x="{(x1 + x2) / 2:.1f}" y="{yb + 32}" font-size="10.5" fill="{INK2}" '
                       f'text-anchor="middle">L{rows[start]["index"]}-L{rows[i - 1]["index"]}</text>')
            start = i
    out.append(f'<text x="{LEFT}" y="{yb + 58}" font-size="11" fill="{INK2}">Layers in model order (L0 = first conv). '
               f'mIoU differences under ~0.5 points are within noise on 114 objects; negative = slightly better. '
               f'Data: layers.csv</text>')
    out.append("</svg>")
    (D / "layer_sensitivity.svg").write_text("\n".join(out))
    print(D / "layer_sensitivity.svg")


if __name__ == "__main__":
    main()
