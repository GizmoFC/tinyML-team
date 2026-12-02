"""Turn Xcode's exported performance reports into one small table.

[Concept] How does it work ?
  In Xcode, each run in a model's Performance tab can be exported as a .mlperf folder. Save those in
  results/iphone_timing/. This script reads every report there and writes summary.csv with one row
  per run: which model, which chips were allowed, how long a prediction took, and which chip ran
  the operations.

  The first prediction after loading is much slower (the phone is warming up), so the table reports
  the median and the 95th percentile over all predictions, and lists the first one separately.

  It also removes personal details from each report so the files are safe to commit to a public
  repo: the phone's serial number, device ID and storage size are deleted, the phone's name is
  replaced by its model, the model's path on the Mac is cut down to the file name, and the folder is
  renamed to <model>_<chips>.mlperf. The timings and everything else stay the same.

Usage:
  python scripts/summarize_iphone_timing.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# Core ML's MLComputeUnits values -> (label for the table, short name for the folder)
UNITS = {0: ("CPU only", "cpu_only"), 1: ("CPU + GPU", "cpu_gpu"), 2: ("All", "all"), 3: ("CPU + Neural Engine", "cpu_ne")}
DELETE = ("deviceID", "serialNumber", "capacity")


def ms(seconds: list[float]) -> list[float]:
    return [1000 * s for s in seconds]


def percentile(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[int(round(p * (len(s) - 1)))]


def chips_used(report: dict) -> Counter:
    """How many operations ran on each chip (constants are skipped: they do no work)."""
    ops = report["deviceResults"]["modelStructure"]["program"]["_0"]["functions"]["main"]["block"]["operations"]
    used = Counter()
    for op in ops:
        usage = op.get("deviceUsage")
        if usage:
            used[next(iter(usage["preferred"]["deviceType"]))] += 1
    return used


def summarize(path: Path) -> dict:
    report = json.loads(path.read_text())
    res = report["deviceResults"]
    predict, load = ms(res["predict"]["samples"]), ms(res["load"]["samples"])
    used = chips_used(report)
    return {
        "model": report["modelMetadata"]["fileName"],
        "size_MB": round(report["modelMetadata"]["size"] / 2**20, 1),
        "compute_units": UNITS.get(report["computeUnit"], (str(report["computeUnit"]),))[0],
        "device": report["deviceInfo"]["modelName"],
        "os": report["deviceInfo"]["osNameAndVersionWithoutBuildNumber"],
        "predictions": len(predict),
        "predict_ms_median": round(statistics.median(predict), 2),
        "predict_ms_p95": round(percentile(predict, 0.95), 2),
        "predict_ms_min": round(min(predict), 2),
        "first_predict_ms": round(predict[0], 1),
        "load_ms_median": round(statistics.median(load), 1),
        "ops_on_gpu": used.get("gpu", 0),
        "ops_on_cpu": used.get("cpu", 0),
        "ops_on_neural_engine": used.get("neuralEngine", 0),
        "report": path.parent.name,
    }


def remove_personal_details(path: Path) -> Path:
    """Clean one report (see the top of this file) and rename its folder. Returns the report's new path."""
    report = json.loads(path.read_text())
    info, meta = report.get("deviceInfo", {}), report.get("modelMetadata", {})
    before = json.dumps(report, sort_keys=True)
    for key in DELETE:
        info.pop(key, None)
    if "displayName" in info:
        info["displayName"] = info.get("modelName", "iPhone")  # the phone's own name usually has the owner's name in it
    if "modelUrl" in meta:
        meta["modelUrl"] = meta["modelUrl"].rstrip("/").rsplit("/", 1)[-1]  # drops /Users/<name>/...
    if json.dumps(report, sort_keys=True) != before:
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    short = UNITS.get(report.get("computeUnit"), (None, f"units{report.get('computeUnit')}"))[1]
    base = f"{meta.get('fileName', 'model')}_{short}"
    if re.fullmatch(re.escape(base) + r"(_\d+)?", path.parent.stem):
        return path  # already named <model>_<chips> (or <model>_<chips>_2 for a repeat run)
    wanted, n = path.parent.with_name(f"{base}.mlperf"), 2
    while wanted.exists():  # the same model and setting exported twice: keep both
        wanted, n = path.parent.with_name(f"{base}_{n}.mlperf"), n + 1
    path.parent.rename(wanted)
    return wanted / path.name


def personal_details_left(path: Path) -> list[str]:
    """Things that should not be in a public report. Empty list = clean."""
    text = path.read_text()
    info = json.loads(text).get("deviceInfo", {})
    found = [key for key in DELETE if key in info]
    if "/Users/" in text:
        found.append("a path into someone's home folder")
    if info.get("displayName") != info.get("modelName"):
        found.append("the phone's own name")
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=REPO / "results" / "iphone_timing")
    args = ap.parse_args()

    reports = sorted(args.dir.glob("*.mlperf/report.json"))
    if not reports:
        raise SystemExit(f"no .mlperf reports in {args.dir}")
    rows = []
    for path in reports:
        path = remove_personal_details(path)
        left = personal_details_left(path)
        if left:
            raise SystemExit(f"{path.parent.name} still contains: {', '.join(left)}. Do not commit it.")
        rows.append(summarize(path))
    rows.sort(key=lambda r: (r["model"], r["compute_units"]))
    out = args.dir / "summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'model':22s}{'chips allowed':22s}{'median':>9s}{'p95':>8s}{'first':>9s}{'load':>8s}   ran on")
    for r in rows:
        where = f"GPU {r['ops_on_gpu']}, CPU {r['ops_on_cpu']}, Neural Engine {r['ops_on_neural_engine']}"
        print(f"{r['model']:22s}{r['compute_units']:22s}{r['predict_ms_median']:7.1f}ms{r['predict_ms_p95']:6.1f}ms"
              f"{r['first_predict_ms']:7.0f}ms{r['load_ms_median']:6.0f}ms   {where}")
    print(f"\n{rows[0]['device']}, {rows[0]['os']}. {len(rows)} report(s) cleaned of personal details. Wrote {out}")


if __name__ == "__main__":
    main()
