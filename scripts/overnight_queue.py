"""Run a list of measurements one after another, and keep going if one of them fails.

[Concept] How does it work ?
  Each step is an ordinary command from this repo. A step that fails or runs past its time limit is
  noted and skipped, so one problem cannot cost the whole night. Progress is written to
  data/diag/queue_status*.json after every step.

Plans:
  night     the Nov 30 diagnosis: pruning check, FP32 export, FP16/FP32 accuracy on each chip setting,
            Core ML against PyTorch part by part, candidate fixes, pruning sensitivity scan
  followup  about 20 minutes: FP16 on CPU + GPU, then the mixed FP16/FP32 candidates
  fullval   about 1.5 hours: accuracy on all 500 val photos, the numbers we report
  test      about 2.5 hours: accuracy on the 1,000 held-out test photos, for the stock and the
            pruned encoder, each with 16-bit and with 8-bit weights
  all       about 4.5 hours: everything from the original weights to the graphs. Export to Core ML,
            8-bit weights, pruning, accuracy on val and test, one summary table. This is what
            ./run_all.sh starts. With --quick it uses 20 photos, takes about 15 minutes, and writes
            to coreml/quick and results/quick so that it cannot overwrite real results.

Usage (macOS, from the repo root, with the venv active). caffeinate keeps the Mac awake:
  ./run_all.sh --quick                                            # the same as --plan all --quick
  caffeinate -ims python scripts/overnight_queue.py --plan fullval 2>&1 | tee data/fullval.log
  caffeinate -ims python scripts/overnight_queue.py --plan test 2>&1 | tee data/test.log
  python scripts/overnight_queue.py --list        # only print the plan
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DIAG = REPO / "data" / "diag"
PY = sys.executable  # the Python that started this script, i.e. the venv's
E16, E32 = "coreml/L0_encoder_fp16.mlpackage", "coreml/L0_encoder_fp32.mlpackage"
D16, D32 = "coreml/L0_decoder_fp16.mlpackage", "coreml/L0_decoder_fp32.mlpackage"
CUTS = "stage4:0.5,stage3:0.25,neck:0.25"  # our pruned encoder: the share of hidden channels cut in each part
PRUNED = "stage4-50_stage3-25_neck-25"     # the name the pruning and export scripts give that encoder
FIRST_PHOTOS = 100                         # the compressed encoders are pruned and scored on the first 100 val photos
QUICK_PHOTOS = 20                          # photos per accuracy step with --quick


def score(encoder: str, decoder: str, units: str, out: str, photos: int | None = None, split: str = "val") -> list[str]:
    """Command line for the team's Core ML accuracy check on the first `photos` photos of `split` (all if None)."""
    limit = ["--limit", str(photos)] if photos else []
    return [PY, "-m", "team_sam.evaluate", "--split", split, "--backend", "coreml", *limit,
            "--encoder", encoder, "--decoder", decoder, "--compute-units", units, "--out", out]


def diag(tag: str) -> str:
    return str(DIAG / f"iou_{tag}.jsonl")


def candidate_steps(pattern: str, decoder: str, note: str = ""):
    """One accuracy step for every candidate-fix encoder in coreml/variants whose file name matches."""
    for path in sorted(glob.glob(str(REPO / "coreml" / "variants" / pattern))):
        name = Path(path).stem.replace("L0_encoder_", "")
        yield f"Core ML accuracy on 50 photos: candidate {name}{note}", \
            score(os.path.relpath(path, REPO), decoder, "ALL", diag(f"variant_{name}_ALL"), 50), 40


def night_steps():
    """Yields (description, command, time limit in minutes). Later steps are built when they are reached,
    because the candidate-fix models only exist after the step that creates them."""
    yield "pruning check: is the cut exact, and how far does each part's cut move the embedding", \
        [PY, "scripts/check_prune_exact.py"], 20
    yield "export the FP32 Core ML models (with the per-part files)", \
        [PY, "export/export_coreml.py", "--out", "coreml", "--precision", "fp32", "--per-stage"], 30

    for enc, dec, units in [(E16, D16, "ALL"), (E16, D16, "CPU_ONLY"), (E32, D32, "ALL"),
                            (E32, D32, "CPU_ONLY"), (E32, D16, "ALL"), (E16, D32, "ALL")]:
        tag = f"{'enc16' if enc == E16 else 'enc32'}_{'dec16' if dec == D16 else 'dec32'}_{units}"
        yield f"Core ML accuracy on 100 photos: {tag}", score(enc, dec, units, diag(tag), 100), 60

    yield "number ranges inside PyTorch", [PY, "scripts/diagnose_coreml.py", "--only", "ranges"], 20
    for units in ["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"]:
        yield f"Core ML against PyTorch, part by part: {units}", \
            [PY, "scripts/diagnose_coreml.py", "--only", "parts", "--units", units], 45
    yield "candidate fixes: build each one and compare its embedding with PyTorch", \
        [PY, "scripts/diagnose_coreml.py", "--only", "variants"], 150
    yield from candidate_steps("L0_encoder_*.mlpackage", D32)

    yield "pruning sensitivity scan (PyTorch, 100 photos, five cut sizes)", \
        [PY, "scripts/sensitivity_scan.py", "--ratios", "0.125", "0.25", "0.375", "0.5", "0.75"], 360


def followup_steps():
    """After the night run showed that FP16 breaks stages 3 and 4 on the CPU and the Neural Engine but
    not on the GPU: confirm the GPU result with real accuracy numbers, then build and score the mixed
    FP16/FP32 candidates."""
    yield "Core ML accuracy on 100 photos: FP16 on CPU + GPU (no Neural Engine)", \
        score(E16, D16, "CPU_AND_GPU", diag("enc16_dec16_CPU_AND_GPU"), 100), 60
    yield "candidate fixes: build each one and compare its embedding with PyTorch", \
        [PY, "scripts/diagnose_coreml.py", "--only", "variants"], 60
    yield from candidate_steps("L0_encoder_fp32_*.mlpackage", D16, ", all chips")


def fullval_steps():
    """Accuracy on all 500 val photos (3,241 objects) for the baseline and the alternatives, written to
    results/."""
    mixed = "coreml/variants/L0_encoder_fp32_proj34.mlpackage"  # FP16 except the 1x1 output convs of stages 3-4

    def full(encoder: str, decoder: str, units: str, name: str) -> list[str]:
        return score(encoder, decoder, units, f"results/{name}_coreml_val_{units}.jsonl")

    yield "baseline, all 500 photos: FP16 on CPU + GPU", full(E16, D16, "CPU_AND_GPU", "fp16"), 60
    yield "conversion check, all 500 photos: FP32 on CPU + GPU", full(E32, D32, "CPU_AND_GPU", "fp32"), 60
    yield "FP16 on CPU only, all 500 photos", full(E16, D16, "CPU_ONLY", "fp16"), 60
    yield "FP16 with all chips allowed, all 500 photos", full(E16, D16, "ALL", "fp16"), 60
    if (REPO / mixed).exists():
        yield "mixed FP16/FP32 encoder on CPU only, all 500 photos", full(mixed, D16, "CPU_ONLY", "fp16_proj34fp32"), 60
        yield "mixed FP16/FP32 encoder on CPU + GPU, all 500 photos", full(mixed, D16, "CPU_AND_GPU", "fp16_proj34fp32"), 60


def test_scores(models: str, results: str, photos: int | None = None):
    """Accuracy on the held-out test photos, on CPU + GPU, written to <results>/test/. The baseline
    comes first, then the smallest model. `models` is the folder with the Core ML files; `photos`
    limits the run to the first few photos."""

    def test(encoder: str, name: str) -> list[str]:
        return score(f"{models}/L0_{encoder}.mlpackage", f"{models}/L0_decoder_fp16.mlpackage", "CPU_AND_GPU",
                     f"{results}/test/{name}.jsonl", photos, split="test")

    yield "test photos: stock encoder, 16-bit (the baseline)", test("encoder_fp16", "stock_fp16"), 90
    yield "test photos: pruned encoder, 8-bit weights", test(f"{PRUNED}_encoder_w8", "pruned_w8"), 90
    yield "test photos: stock encoder, 8-bit weights", test("encoder_w8", "stock_w8"), 90
    yield "test photos: pruned encoder, 16-bit", test(f"{PRUNED}_encoder_fp16", "pruned_fp16"), 90


def test_steps():
    """All 1,000 held-out test photos (6,819 objects). They were not used to choose anything."""
    if not (REPO / "coreml/L0_encoder_w8.mlpackage").exists():
        yield "make the stock encoder with 8-bit weights", [PY, "export/quantize_coreml.py", E16], 15
    yield from test_scores("coreml", "results")


def all_steps(quick: bool = False):
    """Everything, from the original weights to the summary table and the graphs.

    quick=True runs the same steps on QUICK_PHOTOS photos and keeps its files apart (coreml/quick,
    results/quick). The pruned encoder it makes is measured on fewer photos, so it is close to ours
    but not the same, and no graphs are drawn."""
    models, results = ("coreml/quick", "results/quick") if quick else ("coreml", "results")
    photos = QUICK_PHOTOS if quick else None         # for the runs on a whole split (None = every photo)
    first = QUICK_PHOTOS if quick else FIRST_PHOTOS  # for pruning, and for the compressed encoders on val
    stock, pruned = f"{models}/L0_encoder", f"{models}/L0_{PRUNED}_encoder"
    decoder = f"{models}/L0_decoder_fp16.mlpackage"
    cut_model = f"{results}/final_pruning/models/{PRUNED}.pt"
    log = ["--log", f"{results}/quantization.jsonl"]

    if not (REPO / "assets/checkpoints/efficientvit_sam_l0.pt").exists() or not (REPO / "data/coco/val2017").exists():
        yield "download the model weights and the COCO val photos (about 1 GB)", ["bash", "scripts/setup_assets.sh"], 90
    yield "export the stock encoder and both decoders to Core ML", [PY, "export/export_coreml.py", "--out", models], 20
    yield "stock encoder: 8-bit weights", [PY, "export/quantize_coreml.py", f"{stock}_fp16.mlpackage", *log], 15
    yield "prune the encoder and refit it, no retraining (PyTorch)", \
        [PY, "scripts/sensitivity_scan.py", "--limit", str(first), "--importance", "activation", "--reconstruct",
         "--save", "--combos", CUTS, "--out", f"{results}/final_pruning"], 60
    yield "export the pruned encoder to Core ML", [PY, "export/export_coreml.py", "--pruned", cut_model, "--out", models], 20
    yield "pruned encoder: 8-bit weights", [PY, "export/quantize_coreml.py", f"{pruned}_fp16.mlpackage", *log], 15

    limit = ["--limit", str(photos)] if photos else []
    yield "val photos: the original model in PyTorch", \
        [PY, "-m", "team_sam.evaluate", "--split", "val", *limit, "--out", f"{results}/fp32_torch_val.jsonl"], 90
    for units in ["CPU_AND_GPU", "CPU_ONLY", "ALL"]:
        yield f"val photos: 16-bit Core ML, {units}", \
            score(f"{stock}_fp16.mlpackage", decoder, units, f"{results}/fp16_coreml_val_{units}.jsonl", photos), 60
    for name, encoder, out in [
            ("stock encoder, 8-bit weights", f"{stock}_w8", "quant_sensitivity/validation_100img/w8_default_keep_proj3_proj4"),
            ("pruned encoder, 16-bit", f"{pruned}_fp16", f"pruned_coreml/{PRUNED}_fp16"),
            ("pruned encoder, 8-bit weights", f"{pruned}_w8", f"pruned_coreml/{PRUNED}_w8")]:
        yield f"first {first} val photos: {name}", \
            score(f"{encoder}.mlpackage", decoder, "CPU_AND_GPU", f"{results}/{out}.jsonl", first), 30
    yield from test_scores(models, results, photos)

    yield "one table of all the accuracy results", [PY, "scripts/summarize_results.py", "--results", results], 10
    if not quick:
        for graph in ["plot_coreml_accuracy", "plot_first_mask_time", "plot_pruning_fixes"]:
            yield f"graph: {graph}", [PY, f"scripts/{graph}.py"], 5


PLANS = {"night": night_steps, "followup": followup_steps, "fullval": fullval_steps, "test": test_steps,
         "all": all_steps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", choices=sorted(PLANS), default="night", help="which list of steps to run")
    ap.add_argument("--list", action="store_true", help="print the plan and exit")
    ap.add_argument("--quick", action="store_true", help="with --plan all: a short run on 20 photos, kept apart")
    args = ap.parse_args()
    if args.quick and args.plan != "all":
        ap.error("--quick only goes with --plan all")
    steps = (lambda: all_steps(quick=True)) if args.quick else PLANS[args.plan]

    if args.list:
        for i, (name, cmd, minutes) in enumerate(steps(), 1):
            print(f"{i:2d}. {name}  (limit {minutes} min)\n      {' '.join(cmd)}")
        if args.plan in ("night", "followup"):
            print("(candidate-fix scoring steps appear once the candidates have been built)")
        return

    DIAG.mkdir(parents=True, exist_ok=True)
    plan = args.plan + ("_quick" if args.quick else "")
    status_file = DIAG / ("queue_status.json" if plan == "night" else f"queue_status_{plan}.json")
    env = dict(os.environ, PYTHONUNBUFFERED="1")  # so progress lines reach the log as they happen
    status = []
    started = time.time()
    for i, (name, cmd, minutes) in enumerate(steps(), 1):
        print(f"\n===== step {i}: {name}  [{time.strftime('%H:%M:%S')}]\n$ {' '.join(cmd)}", flush=True)
        t0 = time.time()
        try:
            code = subprocess.run(cmd, cwd=REPO, env=env, timeout=minutes * 60).returncode
            outcome = "ok" if code == 0 else f"failed (exit code {code})"
        except subprocess.TimeoutExpired:
            outcome = f"stopped at its {minutes} min time limit"
        except Exception as e:  # e.g. the command could not be started
            outcome = f"could not run: {e!r}"
        status.append({"step": i, "name": name, "outcome": outcome, "minutes": round((time.time() - t0) / 60, 1)})
        status_file.write_text(json.dumps(status, indent=1))
        print(f"===== step {i}: {outcome} after {status[-1]['minutes']} min", flush=True)

    print(f"\n===== QUEUE FINISHED in {(time.time() - started) / 60:.0f} min  [{time.strftime('%H:%M:%S')}]")
    for s in status:
        print(f"  {s['step']:2d}. {s['outcome']:<34s} {s['minutes']:6.1f} min  {s['name']}")


if __name__ == "__main__":
    main()
