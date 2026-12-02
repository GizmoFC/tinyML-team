"""Summarize TEAMBench CSVs from the iPhone (ios/TEAMBench, "Share CSV") into one table.

For every CSV in results/iphone/: p50 / p95 latency (ms) per compute-unit setting and metric
(encoder, decoder, first_mask, repeat_prompt) plus model load time, and a thermal-drift check
(median first_mask in the first 5 vs. last 5 timed trials).

Memory rows (mem_before_load_mb, mem_after_load_mb, mem_end_of_run_mb, mem_peak_mb: app physical footprint in MB) go to
memory.csv. Accuracy check rows (acc_emb_cosine, acc_mask_iou: each setting vs CPU + GPU, 1.0 = identical) are
summarized per run in accuracy.csv.

If a baseline encoder is present (default L0_encoder_fp16), every other encoder is compared with it
per compute unit, pooling repeated runs of the same encoder:
  - change in mean p50 / p95 across runs, in ms and %
  - 95% bootstrap CI that resamples the 20 images (all runs pooled; covers image-to-image variation)
  - run-level check: with several runs each, "separated" = every run of one encoder beats every run of
    the other. If there is no real difference that happens by chance with probability
    p = 2 / C(n+m, n) (e.g. 3 runs each: p = 0.1 two-sided, 0.05 one-sided). This covers
    run-to-run variation, which the bootstrap CI does not.

  python scripts/summarize_iphone_bench.py   # -> results/iphone/summary.csv, memory.csv, accuracy.csv, comparison.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
METRICS = ["encoder", "decoder", "first_mask", "repeat_prompt"]


def load(path: Path) -> tuple[dict, dict]:
    """(header fields, {(compute_units, metric): {(trial, image): ms}})."""
    lines = path.read_text().splitlines()
    header = dict(re.findall(r"(\w+)=(\S+)", lines[0])) if lines[0].startswith("#") else {}
    header["file"] = path.name
    data = defaultdict(dict)
    for r in csv.DictReader(l for l in lines if not l.startswith("#")):
        data[(r["compute_units"], r["metric"])][(int(r["trial"]), int(r["image"]))] = float(r["ms"])
    return header, data


def by_image(samples: dict) -> dict[int, np.ndarray]:
    out = defaultdict(list)
    for (_, img), v in samples.items():
        out[img].append(v)
    return {k: np.array(v) for k, v in out.items()}


def bootstrap_diff(a: dict, b: dict, stat, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI of stat(b) - stat(a), resampling images (all trials of a drawn image come along)."""
    ia, ib = by_image(a), by_image(b)
    imgs = sorted(set(ia) & set(ib))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(imgs, len(imgs))
        diffs.append(stat(np.concatenate([ib[i] for i in pick])) - stat(np.concatenate([ia[i] for i in pick])))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=REPO / "results" / "iphone")
    ap.add_argument("--baseline", default="L0_encoder_fp16")
    args = ap.parse_args()

    runs = [load(p) for p in sorted(args.dir.glob("bench_*.csv"))]
    if not runs:
        raise SystemExit(f"no bench_*.csv in {args.dir}")
    p50 = lambda x: float(np.percentile(x, 50))  # same linear interpolation as Benchmark.swift
    p95 = lambda x: float(np.percentile(x, 95))

    rows = []
    for h, d in runs:
        cus = sorted({cu for cu, _ in d}, key=["cpuOnly", "cpuAndGPU", "cpuAndNeuralEngine", "all"].index)
        for cu in cus:
            load_ms = next(iter(d.get((cu, "model_load"), {0: float("nan")}).values()))
            fm = d[(cu, "first_mask")]
            first5 = [v for (t, _), v in fm.items() if t < 5]
            last5 = [v for (t, _), v in fm.items() if t >= max(t for t, _ in fm) - 4]
            for m in METRICS:
                x = np.array(list(d[(cu, m)].values()))
                rows.append({
                    "encoder": h.get("encoder"), "device": h.get("device"), "ios": h.get("ios"),
                    "compute_units": cu, "metric": m, "p50_ms": round(p50(x), 2), "p95_ms": round(p95(x), 2),
                    "mean_ms": round(float(x.mean()), 2), "n": len(x),
                    "model_load_ms": round(load_ms, 1),
                    "first_mask_p50_first5_trials": round(p50(first5), 2),
                    "first_mask_p50_last5_trials": round(p50(last5), 2),
                    "thermal_at_end": h.get("thermal"), "file": h["file"],
                })
    with open(args.dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'encoder':18s}{'units':11s}{'metric':15s}{'p50':>8s}{'p95':>8s}  (ms)")
    for r in rows:
        print(f"{r['encoder']:18s}{r['compute_units']:11s}{r['metric']:15s}{r['p50_ms']:8.1f}{r['p95_ms']:8.1f}")
    print("\nmodel load (ms) and first_mask drift (p50, first 5 -> last 5 trials):")
    for r in rows:
        if r["metric"] == "first_mask":
            print(f"  {r['encoder']:18s}{r['compute_units']:11s} load {r['model_load_ms']:7.0f}   "
                  f"drift {r['first_mask_p50_first5_trials']:.1f} -> {r['first_mask_p50_last5_trials']:.1f}")

    mem = []
    for h, d in runs:
        for (cu, m), samp in d.items():
            if m == "mem_peak_mb":
                g = lambda k: next(iter(d.get((cu, k), {0: float("nan")}).values()))
                mem.append({"encoder": h.get("encoder"), "compute_units": cu, "units_in_run": h.get("units"),
                            "accuracy_check": h.get("accuracy_ref"), "before_load_mb": g("mem_before_load_mb"),
                            "after_load_mb": g("mem_after_load_mb"), "end_of_run_mb": g("mem_end_of_run_mb"), "peak_mb": g("mem_peak_mb"),
                            "load_added_mb": round(g("mem_after_load_mb") - g("mem_before_load_mb"), 1),
                            "peak_added_mb": round(g("mem_peak_mb") - g("mem_before_load_mb"), 1), "file": h["file"]})
    if mem:
        with open(args.dir / "memory.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(mem[0]))
            w.writeheader()
            w.writerows(mem)
        print("\nmemory (MB, app physical footprint; clean only with a fresh launch, one setting, accuracy check off):")
        for r in mem:
            flag = "" if r["accuracy_check"] == "off" and r["units_in_run"] == r["compute_units"] else "   (not a clean memory run)"
            print(f"  {r['encoder']:18s}{r['compute_units']:11s} peak {r['peak_mb']:6.0f}  after load {r['after_load_mb']:6.0f}"
                  f"  before load {r['before_load_mb']:6.0f}  -> models + running add {r['peak_added_mb']:.0f}{flag}")

    acc = []
    for h, d in runs:
        for (cu, m), samp in d.items():
            if m == "acc_emb_cosine":
                c = np.array(list(samp.values()))
                iou = np.array(list(d.get((cu, "acc_mask_iou"), {}).values()) or [float("nan")])
                acc.append({"encoder": h.get("encoder"), "compute_units": cu, "reference": h.get("accuracy_ref"),
                            "cosine_mean": round(float(c.mean()), 5), "cosine_min": round(float(c.min()), 5),
                            "mask_iou_mean": round(float(iou.mean()), 4), "mask_iou_min": round(float(iou.min()), 4),
                            "file": h["file"]})
    if acc:
        with open(args.dir / "accuracy.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(acc[0]))
            w.writeheader()
            w.writerows(acc)
        print("\naccuracy vs CPU+GPU (1.0 = identical output):")
        for r in acc:
            print(f"  {r['encoder']:18s}{r['compute_units']:11s} cosine mean {r['cosine_mean']:.4f} min {r['cosine_min']:.4f}"
                  f"   mask IoU mean {r['mask_iou_mean']:.3f} min {r['mask_iou_min']:.3f}   ({r['file']})")

    groups = defaultdict(list)
    for h, d in runs:
        groups[h.get("encoder")].append(d)
    if args.baseline not in groups:
        return
    comp = []
    for enc, ds in groups.items():
        if enc == args.baseline:
            continue
        bs = groups[args.baseline]
        keys = sorted({k for d in ds for k in d if k[1] in METRICS} & {k for d in bs for k in d})
        for cu, m in keys:
            bruns = [d[(cu, m)] for d in bs if (cu, m) in d]
            eruns = [d[(cu, m)] for d in ds if (cu, m) in d]
            row = {"encoder": enc, "baseline": args.baseline, "compute_units": cu, "metric": m,
                   "runs_base": len(bruns), "runs": len(eruns)}
            for name, stat in (("p50", p50), ("p95", p95)):
                bv = [stat(np.array(list(r.values()))) for r in bruns]
                ev = [stat(np.array(list(r.values()))) for r in eruns]
                # pool runs for the image bootstrap: keys (run, trial, image) -> keep image as the unit
                pool = lambda rs: {(k, t, i): v for k, r in enumerate(rs) for (t, i), v in r.items()}
                lo, hi = bootstrap_diff({(k[0] * 1000 + k[1], k[2]): v for k, v in pool(bruns).items()},
                                        {(k[0] * 1000 + k[1], k[2]): v for k, v in pool(eruns).items()}, stat)
                sep = (max(ev) < min(bv)) or (min(ev) > max(bv))
                n, mm = len(bruns), len(eruns)
                row |= {f"{name}_base_ms_runs": " ".join(f"{v:.2f}" for v in bv),
                        f"{name}_ms_runs": " ".join(f"{v:.2f}" for v in ev),
                        f"{name}_change_ms": round(np.mean(ev) - np.mean(bv), 2),
                        f"{name}_change_pct": round(100 * (np.mean(ev) / np.mean(bv) - 1), 1),
                        f"{name}_change_ci95_images": f"[{lo:.2f}, {hi:.2f}]",
                        f"{name}_runs_separated": sep if n > 1 and mm > 1 else "",
                        f"{name}_separation_p": round(2 / math.comb(n + mm, n), 3) if n > 1 and mm > 1 and sep else ""}
            comp.append(row)
    if comp:
        with open(args.dir / "comparison.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(comp[0]))
            w.writeheader()
            w.writerows(comp)
        print(f"\nchange vs {args.baseline} (negative = faster; mean over runs; CI resamples images only):")
        for r in comp:
            sep = {True: "  runs separated (p=%s)" % r["p50_separation_p"], False: "  runs overlap", "": ""}[r["p50_runs_separated"]]
            print(f"  {r['encoder']:18s}{r['compute_units']:11s}{r['metric']:15s}"
                  f"[{r['runs']} vs {r['runs_base']} runs]  p50 {r['p50_change_ms']:+7.2f} ms ({r['p50_change_pct']:+5.1f}%)"
                  f"   p95 {r['p95_change_ms']:+7.2f} ms ({r['p95_change_pct']:+5.1f}%){sep}")


if __name__ == "__main__":
    main()
