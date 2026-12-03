"""Poster figures for TEAM, in the poster template's colors.

Numbers come from the team repo (GizmoFC/tinyML-team):
- fig_fp16_compute_units: README phase 0 / results/coreml_diagnosis (500 val photos, Mac)
- fig_pruning_fix: results/pruning/NOTES.md on branch sensitivity-scan (tables 1, 2, 4 and 5)
- fig_iphone_tap_time: results/iphone_timing/summary.csv on main (iPhone 17 Pro Max, medians)
- fig_pipeline: the method, no numbers beyond the encoder sizes in results/pruned_coreml/README.md
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

NAVY, TEAL, LIGHT, RED = "#0A3755", "#0A7D8C", "#BED7EB", "#C81E23"
GREY, INK, QUIET = "#A3A9B0", "#1A1A1A", "#5A5F66"
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 15, "axes.edgecolor": QUIET,
                     "axes.labelcolor": QUIET, "xtick.color": QUIET, "ytick.color": INK})
W, H, DPI = 6.9, 3.95, 300   # placeholder size on the poster, inches


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


# ---------------------------------------------------------------- Finding 1: 16-bit by compute unit
fig, ax = plt.subplots(figsize=(W, H), dpi=DPI)
labels = ["CPU + GPU", "CPU only", "All units\n(Neural Engine)"]
vals = [58.1, 47.9, 5.7]
colors = [NAVY, GREY, GREY]
y = [2, 1, 0]
ax.barh(y, vals, color=colors, height=0.6)
for yi, v, c in zip(y, vals, colors):
    ax.text(v + 1.2, yi, f"{v:.1f}", va="center", fontsize=17, fontweight="bold" if c == NAVY else "normal", color=INK)
ax.axvline(57.9, color=RED, ls="--", lw=1.6)
ax.text(57.0, 2.55, "PyTorch FP32: 57.9", color=RED, ha="right", fontsize=13)
ax.set_yticks(y, labels, fontsize=15)
ax.set_xlim(0, 70); ax.set_ylim(-0.5, 2.8)
ax.set_xlabel("1-click mIoU, 16-bit Core ML encoder (500 COCO photos)", fontsize=13)
clean(ax)
fig.tight_layout(); fig.savefig("fig_fp16_compute_units.png", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- Finding 3: pruning fix
fig, ax = plt.subplots(figsize=(W, H), dpi=DPI)
cuts = ["Stage 3, 25%", "Stage 4, 50%", "Neck, 50%"]
methods = [("Plain cut", LIGHT, [52.1, 51.6, 19.3]),
           ("+ bias correction", TEAL, [9.1, 10.6, 16.7]),
           ("+ reconstruction", NAVY, [0.4, 0.1, 3.9])]
bh = 0.26
for j, (name, col, vs) in enumerate(methods):
    ys = [2 - i + (1 - j) * bh for i in range(3)]
    ax.barh(ys, vs, height=bh * 0.92, color=col, label=name)
    for yi, v in zip(ys, vs):
        ax.text(v + 0.8, yi, f"{v:.1f}", va="center", fontsize=12.5,
                fontweight="bold" if j == 2 else "normal", color=INK if j == 2 else QUIET)
ax.set_yticks([2, 1, 0], cuts, fontsize=15)
ax.set_xlim(0, 62); ax.set_ylim(-0.55, 2.75)
ax.set_xlabel("Drop in 1-click mIoU (points, lower is better)", fontsize=13)
ax.legend(loc="lower right", frameon=False, fontsize=12.5)
clean(ax)
fig.text(0.99, 0.01, "Plain cut: 100 photos. Fixes: 30 photos. No retraining.", ha="right", fontsize=10, color=QUIET)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("fig_pruning_fix.png", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- Finding 4: iPhone time to first mask
fig, ax = plt.subplots(figsize=(W, H), dpi=DPI)
rows = [("Stock models", 17.7, 92.8), ("Fixed-size decoder", 17.7, 3.3), ("Final: pruned + 8-bit", 15.1, 3.3)]
y = [2, 1, 0]
for yi, (name, enc, dec) in zip(y, rows):
    ax.barh(yi, enc, color=NAVY, height=0.55, label="Encoder" if yi == 2 else None)
    ax.barh(yi, dec, left=enc, color=GREY, height=0.55, label="Decoder" if yi == 2 else None)
    ax.text(enc + dec + 2, yi, f"{enc + dec:.1f} ms", va="center", fontsize=17,
            fontweight="bold" if yi == 0 else "normal", color=INK)
ax.set_yticks(y, [r[0] for r in rows], fontsize=15)
ax.get_yticklabels()[2].set_fontweight("bold")
ax.set_xlim(0, 135); ax.set_ylim(-0.5, 2.9)
ax.set_xlabel("Time to first mask, iPhone 17 Pro Max (median ms)", fontsize=13)
ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=13, bbox_to_anchor=(1.0, 1.08))
clean(ax)
fig.tight_layout(); fig.savefig("fig_iphone_tap_time.png", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- Methodology: pipeline diagram
PW, PH = 9.4, 2.35
fig = plt.figure(figsize=(PW, PH), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, PW); ax.set_ylim(0, PH); ax.axis("off")


def node(x, y, w, h, title, sub, fill="white", edge=NAVY, tcol=INK, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fill, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=15, fontweight="bold", color=tcol)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=12.5, color=tcol if fill != "white" else QUIET)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=QUIET, lw=1.4))


bw, bh2, gap, top = 2.12, 0.9, 0.27, 1.3
xs = [0.08 + i * (bw + gap) for i in range(4)]
node(xs[0], top, bw, bh2, "Stock L0 encoder", "58.7 MB, 34.8 GMACs")
node(xs[1], top, bw, bh2, "Channel pruning", "+ least-squares refit")
node(xs[2], top, bw, bh2, "8-bit weights", "10 layers kept 16-bit")
node(xs[3], top, bw, bh2, "Core ML", "26 MB, CPU + GPU", fill=NAVY, edge=NAVY, tcol="white")
for i in range(3):
    arrow(xs[i] + bw, top + bh2 / 2, xs[i + 1], top + bh2 / 2)
node(xs[0], 0.12, 2 * bw + gap, 0.85, "Prompt encoder + mask decoder", "same weights, fixed-size per point count")
node(xs[3], 0.12, bw, 0.85, "iPhone app", "tap, mask, edit", fill=TEAL, edge=TEAL, tcol="white")
arrow(xs[0] + 2 * bw + gap, 0.545, xs[3], 0.545)
arrow(xs[3] + bw / 2, top, xs[3] + bw / 2, 0.97)
ax.text(xs[2] + 0.55, 0.66, "runs on every tap", ha="center", fontsize=12, color=QUIET)
fig.savefig("fig_pipeline.png", facecolor="white"); plt.close(fig)
print("figures written")
