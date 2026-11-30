"""Find where the Core ML model stops matching PyTorch, and which export settings fix it.

[Concept] Why does this exist ?
  On a Mac, the FP16 Core ML export scored 3% one-click mIoU where PyTorch scores 65% (5 val photos,
  Nov 30). This script looks for the cause in three steps and writes one table per step:
  1. ranges    Run PyTorch and record how large the numbers get in each part of the encoder.
               16-bit floats (FP16) cannot hold anything above 65,504.
  2. parts     Give each exported part (stage0..4, neck, whole encoder, decoder) the exact input
               PyTorch gave it, and compare its output with PyTorch's. Done for the FP16 and FP32
               files and for each chip setting (compute units). Also times each part on this Mac.
  3. variants  Re-export the encoder in several ways and compare its image embedding with PyTorch's:
               FP16 everywhere except one part kept in FP32, and an attention rewrite that stays in
               FP16 but rescales its numbers so they cannot overflow.

Technical Details:
  Needs macOS (Core ML runtime) and both stock exports with the per-part files:
    python export/export_coreml.py --out coreml --per-stage
    python export/export_coreml.py --out coreml --per-stage --precision fp32
  "cosine" is the cosine similarity between the Core ML output and the PyTorch output (1.0 = same
  direction), "rel_err" is |difference| / |PyTorch output|. The photos are the first few benchmark
  photos in ios/TEAMBench/BenchImages (--photos, default 4).
  Timings include Python overhead; they are a rough Mac stand-in, not iPhone numbers.
  Results of the Nov 30 runs are summarized in results/coreml_diagnosis/README.md.

Outputs (data/diag/, git-ignored): ranges.csv, parts_<units>.csv, variants.csv, scopes_seen.txt.
Variant models go to coreml/variants/ (git-ignored).

Usage:
  python scripts/diagnose_coreml.py                       # all three steps
  python scripts/diagnose_coreml.py --only parts --units CPU_ONLY
"""

from __future__ import annotations

import argparse
import copy
import csv
import shutil
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "export"))  # so the team's export script can be imported

from team_sam.model import load_sam  # noqa: E402  (first: it makes the efficientvit code importable)

import coremltools as ct  # noqa: E402
import export_coreml as ex  # noqa: E402  (EncoderWithNorm, Decoder, patch_bicubic_upsample, MEAN, STD)
from coremltools.converters.mil.mil.passes.defs.quantization import FP16ComputePrecision  # noqa: E402
from coremltools.converters.mil.mil.scope import ScopeSource  # noqa: E402

FP16_MAX = 65504.0
PAD_RGB = (124, 116, 104)
PARTS = ["stage0", "stage1", "stage2", "stage3", "stage4", "neck", "encoder", "decoder"]
UNITS = ["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"]

# name, parts kept in FP32, op types kept in FP32, use the FP16-safe attention rewrite
# Chosen after the Nov 30 night run: FP16 breaks in stages 3 and 4 on the CPU and the Neural Engine,
# and the neck breaks on the Neural Engine only. The attention rewrite did not help and is not rebuilt
# (ask for it by name with --variants fp16_safe_attention).
VARIANTS = [
    ("fp16_control", [], [], False),  # same recipe as the stock FP16 export: should reproduce its numbers
    ("fp32_stage3", ["stage3"], [], False),
    ("fp32_stage4", ["stage4"], [], False),
    ("fp32_stage34", ["stage3", "stage4"], [], False),
    ("fp32_proj34", ["proj3", "proj4"], [], False),  # only the 1x1 output conv (+ its BatchNorm) of each block
    ("fp32_stage34_upsample", ["stage3", "stage4", "upsample"], [], False),
    ("fp32_stage34_neck", ["stage3", "stage4", "neck"], [], False),
    ("fp32_proj34_upsample", ["proj3", "proj4", "upsample"], [], False),
]
EXTRA_VARIANTS = [
    ("fp16_safe_attention", [], [], True),
    ("fp32_attention", ["attention"], [], False),
    ("fp32_matmul_div", [], ["matmul", "real_div"], False),  # chosen by op type, needs no module names
]


def log(msg: str) -> None:
    print(msg, flush=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    """Rewrite the whole table after every new row, so a crash loses nothing already measured."""
    if not rows:
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def compare(ref, got) -> dict:
    """How close is `got` (Core ML) to `ref` (PyTorch)? NaN/inf entries are counted, then treated as 0."""
    ref = np.asarray(ref, dtype=np.float64).ravel()
    got = np.asarray(got, dtype=np.float64).ravel()
    if ref.shape != got.shape:
        raise ValueError(f"shape mismatch: PyTorch {ref.shape} vs Core ML {got.shape}")
    finite = np.isfinite(got)
    g = np.where(finite, got, 0.0)
    nr, ng = float(np.linalg.norm(ref)), float(np.linalg.norm(g))
    return {
        "rel_err": float(np.linalg.norm(g - ref) / (nr + 1e-12)),
        "cosine": float(np.dot(g, ref) / (nr * ng + 1e-12)),
        "nonfinite": int((~finite).sum()),
        "same_sign": float(np.mean((g > 0) == (ref > 0))),  # for mask logits: share of pixels on the same side of 0
        "ref_max_abs": float(np.abs(ref).max()),
        "got_max_abs": float(np.abs(g).max()),
    }


def pool(stats: list[dict]) -> dict:
    """Combine the per-photo comparisons of one model into one table row."""
    return {
        "cosine_mean": round(float(np.mean([s["cosine"] for s in stats])), 5),
        "cosine_worst": round(min(s["cosine"] for s in stats), 5),
        "rel_err_mean": round(float(np.mean([s["rel_err"] for s in stats])), 5),
        "rel_err_worst": round(max(s["rel_err"] for s in stats), 5),
        "same_sign_mean": round(float(np.mean([s["same_sign"] for s in stats])), 4),
        "nonfinite": int(sum(s["nonfinite"] for s in stats)),
        "ref_max_abs": round(max(s["ref_max_abs"] for s in stats), 2),
        "got_max_abs": round(max(s["got_max_abs"] for s in stats), 2),
        "photos": len(stats),
    }


def part_of(module_name: str) -> str:
    """Map a module name inside the image encoder ("backbone.stages.4.op_list.1...") to one of our parts."""
    bits = module_name.split(".")
    if bits[:2] == ["backbone", "stages"] and len(bits) > 2:
        return f"stage{bits[2]}"
    if bits[0] in ("neck", "norm"):
        return bits[0]
    return "other"


# ----------------------------------------------------------------------------- inputs and PyTorch reference


def load_canvases(n: int) -> list[Image.Image]:
    """The first n benchmark photos, resized and padded exactly as team_sam/coreml_backend.py does."""
    folder = REPO / "ios" / "TEAMBench" / "BenchImages"
    paths = sorted(folder.glob("bench_*.jpg"), key=lambda p: int(p.stem.split("_")[1]))[:n]
    if not paths:
        raise FileNotFoundError(f"no bench_*.jpg photos in {folder}")
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = 512 / max(w, h)
        canvas = Image.new("RGB", (512, 512), PAD_RGB)
        canvas.paste(im.resize((int(w * s + 0.5), int(h * s + 0.5)), Image.BILINEAR), (0, 0))
        out.append(canvas)
    return out


def canvas_tensor(canvas: Image.Image) -> torch.Tensor:
    """1x3x512x512 float tensor with values 0..255 (what the Core ML encoder receives)."""
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32).copy()).permute(2, 0, 1)[None]


@torch.no_grad()
def torch_reference(sam, canvas: Image.Image) -> dict:
    """Run the original PyTorch encoder part by part and keep every part's input and output."""
    enc = sam.image_encoder
    cur = (canvas_tensor(canvas) - ex.MEAN) / ex.STD
    io, feats = {}, {}
    for i, stage in enumerate(enc.backbone.stages):
        nxt = stage(cur)
        io[f"stage{i}"] = ([cur], nxt)
        feats[f"stage{i}"] = nxt
        cur = nxt
    neck_in = [feats["stage2"], feats["stage3"], feats["stage4"]]
    emb = enc.norm(enc.neck({"stage2": neck_in[0], "stage3": neck_in[1], "stage4": neck_in[2]})["sam_encoder"])
    io["neck"] = (neck_in, emb)
    io["encoder"] = (canvas, emb)
    return io


def feed_and_reference(part: str, io: dict):
    """(inputs for the Core ML model, name of the output to read or None for "the only one", PyTorch output)."""
    if part == "encoder":
        return {"image": io["encoder"][0]}, "image_embeddings", io["encoder"][1].numpy()
    if part == "decoder":
        emb, coords, labels = io["decoder"][0]
        feed = {"image_embeddings": emb.numpy(), "point_coords": coords.numpy(), "point_labels": labels.numpy()}
        return feed, "low_res_masks", io["decoder"][1].numpy()
    inputs, out = io[part]
    return {f"in{i}": t.numpy() for i, t in enumerate(inputs)}, None, out.numpy()


def load_coreml(path: Path, unit: str):
    return ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, unit))


def read_output(result: dict, name):
    return result[name] if name is not None else next(iter(result.values()))


# ----------------------------------------------------------------------------- step 1: ranges


@torch.no_grad()
def run_ranges(sam, canvases, out_dir: Path) -> None:
    """Largest numbers PyTorch produces in each part, and inside each attention block."""
    from efficientvit.models.nn.ops import LiteMLA

    enc = sam.image_encoder
    peak: dict[str, float] = {}
    att: dict[str, dict] = {}
    hooks = []

    def leaf_hook(name):
        def fn(_module, _inputs, output):
            if torch.is_tensor(output):
                p = part_of(name)
                peak[p] = max(peak.get(p, 0.0), float(output.abs().max()))

        return fn

    def attention_hook(name):
        # Repeats the arithmetic of LiteMLA.relu_linear_att to see its intermediate sums.
        def fn(m, inputs):
            qkv = m.qkv(inputs[0])
            qkv = torch.cat([qkv] + [op(qkv) for op in m.aggreg], dim=1)
            b, _, h, w = qkv.shape
            qkv = qkv.reshape(b, -1, 3 * m.dim, h * w)
            q, k, v = qkv[:, :, : m.dim], qkv[:, :, m.dim : 2 * m.dim], qkv[:, :, 2 * m.dim :]
            q, k = m.kernel_func(q), m.kernel_func(k)
            vk = torch.matmul(F.pad(v, (0, 0, 0, 1), mode="constant", value=1), k.transpose(-1, -2))
            out = torch.matmul(vk, q)
            r = att.setdefault(name, {"where": name, "kind": "attention", "denominator_min": float("inf")})
            for key, val in (("q_max", q), ("k_max", k), ("v_max", v), ("vk_max", vk),
                             ("numerator_max", out[:, :, :-1]), ("denominator_max", out[:, :, -1:])):
                r[key] = max(r.get(key, 0.0), float(val.abs().max()))
            r["denominator_min"] = min(r["denominator_min"], float(out[:, :, -1:].min()))

        return fn

    for name, m in enc.named_modules():
        if isinstance(m, LiteMLA):
            hooks.append(m.register_forward_pre_hook(attention_hook(name)))
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(leaf_hook(name)))
    try:
        for c in canvases:
            enc((canvas_tensor(c) - ex.MEAN) / ex.STD)
    finally:
        for h in hooks:
            h.remove()

    rows = [{"where": p, "kind": "largest activation", "value": round(v, 2), "fits_fp16": v < FP16_MAX}
            for p, v in sorted(peak.items())]
    for r in att.values():
        biggest = max(r.get(k, 0.0) for k in ("vk_max", "numerator_max", "denominator_max"))
        rows.append({**{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()},
                     "value": round(biggest, 2), "fits_fp16": biggest < FP16_MAX})
    write_csv(out_dir / "ranges.csv", rows)
    log(f"\nLargest numbers in PyTorch over {len(canvases)} photos (FP16 holds at most {FP16_MAX:,.0f}):")
    for r in rows:
        flag = "ok" if r["fits_fp16"] else "TOO LARGE FOR FP16"
        extra = ""
        if r["kind"] == "attention":
            extra = (f"  q {r['q_max']:.1f}  k {r['k_max']:.1f}  v {r['v_max']:.1f}  sums up to {r['value']:,.0f}"
                     f"  denominator {r['denominator_min']:.3g}..{r['denominator_max']:,.0f}")
        log(f"  {r['where']:<52s} {r['value']:>14,.1f}  {flag}{extra}")


# ----------------------------------------------------------------------------- step 2: parts


def run_parts(sam, canvases, coreml_dir: Path, out_dir: Path, units: list[str], precisions: list[str]) -> None:
    dec = ex.Decoder(sam).eval()
    refs = []
    for c in canvases:
        io = torch_reference(sam, c)
        with torch.no_grad():
            coords = torch.tensor([[[400.0, 300.0], [0.0, 0.0]]])  # one tap + the padding point, 1024 frame
            labels = torch.tensor([[1.0, -1.0]])
            masks, _iou = dec(io["encoder"][1], coords, labels)
        io["decoder"] = ((io["encoder"][1], coords, labels), masks)
        refs.append(io)

    rows: list[dict] = []
    table = out_dir / f"parts_{'-'.join(units)}.csv"
    for unit in units:
        for prec in precisions:
            for part in PARTS:
                row = {"part": part, "precision": prec, "units": unit}
                path = coreml_dir / f"L0_{part}_{prec}.mlpackage"
                if not path.exists():
                    row["error"] = f"{path.name} not found"
                else:
                    try:
                        t0 = time.time()
                        ml = load_coreml(path, unit)
                        row["load_s"] = round(time.time() - t0, 1)
                        stats, feed = [], None
                        for io in refs:
                            feed, out_name, want = feed_and_reference(part, io)
                            stats.append(compare(want, read_output(ml.predict(feed), out_name)))
                        row.update(pool(stats))
                        times = []
                        for _ in range(5):  # the model is warm by now
                            t0 = time.perf_counter()
                            ml.predict(feed)
                            times.append((time.perf_counter() - t0) * 1e3)
                        row["predict_ms_median"] = round(statistics.median(times), 2)
                        del ml
                    except Exception as e:  # keep going: one broken model must not stop the table
                        row["error"] = f"{type(e).__name__}: {e}"[:300]
                        traceback.print_exc()
                rows.append(row)
                write_csv(table, rows)
                if "error" in row:
                    log(f"  {part:8s} {prec} {unit:11s} ERROR {row['error']}")
                else:
                    log(f"  {part:8s} {prec} {unit:11s} cosine {row['cosine_mean']:.4f} (worst {row['cosine_worst']:.4f})"
                        f"  rel err {row['rel_err_mean']:.4f}  non-finite {row['nonfinite']}"
                        f"  {row['predict_ms_median']:.1f} ms")
    log(f"wrote {table}")


# ----------------------------------------------------------------------------- step 3: variants


def scope_lists(op) -> tuple[list[str], list[str]]:
    """(module names, module types) from the PyTorch model that this Core ML op came from."""
    scopes = getattr(op, "scopes", None) or {}
    names = scopes.get(ScopeSource.TORCHSCRIPT_MODULE_NAME) or []
    types = scopes.get(ScopeSource.TORCHSCRIPT_MODULE_TYPE) or []
    return [str(x) for x in names], [str(x) for x in types]


def op_in_part(names: list[str], types: list[str], part: str) -> bool:
    """Does an op with these module names/types belong to `part`?

    coremltools reports names like  encoder > backbone > 3 > 1 > main > point_conv > norm
    (list containers such as "stages" and "op_list" are left out), seen in data/diag/scopes_seen.txt.
    """

    def in_stage(k: str) -> bool:
        return any(a in ("backbone", "stages") and b == k for a, b in zip(names, names[1:]))

    if part == "attention":
        return "LiteMLA" in types
    if part == "norm":
        return "LayerNorm2d" in types
    if part == "neck":
        return "neck" in names
    if part == "upsample":  # the neck's resize layers (bicubic, exported as two matmuls)
        return "UpSampleLayer" in types
    if part.startswith("proj"):  # the 1x1 output conv of each block in one stage, with its BatchNorm
        return "point_conv" in names and in_stage(part[4:])
    if part.startswith("stage"):
        return in_stage(part[5:])
    raise ValueError(f"unknown part {part!r}")


def make_selector(keep_parts: list[str], keep_types: set[str], counts: dict, seen: dict):
    """coremltools asks this for every op: True = compute it in FP16, False = leave it in FP32."""

    def selector(op) -> bool:
        names, types = scope_lists(op)
        key = (" > ".join(names[:-1]), " > ".join(types[:-1]))
        seen[key] = seen.get(key, 0) + 1
        keep = op.op_type in keep_types or any(op_in_part(names, types, p) for p in keep_parts)
        counts["fp32" if keep else "fp16"] += 1
        counts.setdefault("types", {})
        counts["types"][op.op_type] = counts["types"].get(op.op_type, 0) + 1
        return not keep

    return selector


def patch_attention_fp16_safe(module) -> int:
    """Rewrite the linear attention so that its numbers stay small enough for FP16.

    The attention output is (V K^T Q) / (1 K^T Q): a weighted average of V. Multiplying K or Q by a
    constant changes the top and the bottom by the same factor, so the result does not change.
    Dividing K, Q and V by their own largest value first keeps every intermediate sum at or below
    256 positions x 32 channels = 8,192 (the original sums can pass 65,504, the FP16 limit).
    V's scale is put back at the end. In exact arithmetic this equals the original attention.
    Returns the number of attention blocks rewritten.
    """
    from efficientvit.models.nn.ops import LiteMLA

    count = 0
    for m in module.modules():
        if isinstance(m, LiteMLA):

            def att(qkv, m=m):
                b, _, h, w = list(qkv.size())
                qkv = torch.reshape(qkv, (b, -1, 3 * m.dim, h * w))
                q, k, v = qkv[:, :, 0 : m.dim], qkv[:, :, m.dim : 2 * m.dim], qkv[:, :, 2 * m.dim :]
                q, k = m.kernel_func(q), m.kernel_func(k)
                q = q / (torch.amax(q, dim=(-2, -1), keepdim=True) + 1e-3)
                k = k / (torch.amax(k, dim=(-2, -1), keepdim=True) + 1e-3)
                v_scale = torch.amax(torch.abs(v), dim=(-2, -1), keepdim=True) + 1e-3
                v = F.pad(v / v_scale, (0, 0, 0, 1), mode="constant", value=1)
                out = torch.matmul(torch.matmul(v, k.transpose(-1, -2)), q)
                out = out[:, :, :-1] / (out[:, :, -1:] + 1e-4) * v_scale
                return torch.reshape(out, (b, -1, h, w))

            m.relu_linear_att = att
            count += 1
    return count


def fresh_encoder(sam, safe_attention: bool):
    """A copy of the encoder prepared for export. The loaded model itself is never changed."""
    enc = copy.deepcopy(sam.image_encoder)
    ex.patch_bicubic_upsample(enc)
    rewritten = patch_attention_fp16_safe(enc) if safe_attention else 0
    return ex.EncoderWithNorm(enc).eval(), rewritten


def convert_encoder(model, selector):
    """Same call as export_coreml.export_encoder, but with a per-op choice between FP16 and FP32."""
    example = torch.rand(1, 3, 512, 512) * 255
    with torch.no_grad():
        # Run once before tracing, as export_coreml.main does. The bicubic patch builds its matrices on
        # the first call; tracing a model that has never run fails torch's "graphs differed" check.
        model(example)
    traced = torch.jit.trace(model, example)
    return ct.convert(
        traced,
        inputs=[ct.ImageType(name="image", shape=(1, 3, 512, 512), color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="image_embeddings")],
        convert_to="mlprogram",
        compute_precision=FP16ComputePrecision(op_selector=selector),
        minimum_deployment_target=ct.target.iOS17,
        skip_model_load=True,
    )


def folder_mb(path: Path) -> float:
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20, 1)


def run_variants(sam, canvases, coreml_dir: Path, out_dir: Path, units: list[str], only: list[str] | None) -> None:
    refs = [torch_reference(sam, c) for c in canvases]
    vdir = coreml_dir / "variants"
    vdir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    seen: dict = {}
    wanted = [v for v in VARIANTS + EXTRA_VARIANTS if v[0] in only] if only else VARIANTS
    for name, keep_parts, keep_types, safe_att in wanted:
        base = {"variant": name, "kept_fp32": "+".join(keep_parts + keep_types) or "nothing",
                "attention_rewrite": safe_att}
        log(f"\nvariant {name}: keep {base['kept_fp32']} in FP32, attention rewrite = {safe_att}")
        try:
            model, rewritten = fresh_encoder(sam, safe_att)
            if safe_att:
                with torch.no_grad():  # the rewrite must not change PyTorch's own answer
                    diffs = [compare(io["encoder"][1].numpy(), model(canvas_tensor(io["encoder"][0])).numpy())
                             for io in refs]
                base["torch_rewrite_rel_err"] = round(max(d["rel_err"] for d in diffs), 6)
                log(f"  rewrote {rewritten} attention blocks; in PyTorch the embedding changes by at most "
                    f"{base['torch_rewrite_rel_err']:.2e} (relative)")
            counts = {"fp16": 0, "fp32": 0}
            ml = convert_encoder(model, make_selector(keep_parts, set(keep_types), counts, seen))
            path = vdir / f"L0_encoder_{name}.mlpackage"
            if path.exists():
                shutil.rmtree(path)
            ml.save(str(path))
            base.update(ops_fp32=counts["fp32"], ops_fp16=counts["fp16"], size_mb=folder_mb(path))
            log(f"  saved {path.name}: {base['size_mb']} MB, {counts['fp32']} ops in FP32, {counts['fp16']} in FP16")
            if not (out_dir / "scopes_seen.txt").exists():
                lines = [f"op types: {sorted(counts.get('types', {}).items(), key=lambda kv: -kv[1])}", ""]
                lines += [f"{n:5d}  {names}  ||  {types}" for (names, types), n in sorted(seen.items(), key=lambda kv: -kv[1])]
                (out_dir / "scopes_seen.txt").write_text("\n".join(lines) + "\n")
        except Exception as e:
            rows.append({**base, "error": f"{type(e).__name__}: {e}"[:300]})
            write_csv(out_dir / "variants.csv", rows)
            traceback.print_exc()
            continue
        for unit in units:
            row = {**base, "units": unit}
            try:
                m2 = load_coreml(path, unit)
                stats = [compare(io["encoder"][1].numpy(), m2.predict({"image": io["encoder"][0]})["image_embeddings"])
                         for io in refs]
                row.update(pool(stats))
                del m2
                log(f"  {unit:11s} cosine {row['cosine_mean']:.4f} (worst {row['cosine_worst']:.4f})"
                    f"  rel err {row['rel_err_mean']:.4f}  non-finite {row['nonfinite']}")
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"[:300]
                traceback.print_exc()
                log(f"  {unit:11s} ERROR {row['error']}")
            rows.append(row)
            write_csv(out_dir / "variants.csv", rows)
    log(f"wrote {out_dir / 'variants.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["ranges", "parts", "variants"], default=None, help="run one step (default: all)")
    ap.add_argument("--units", nargs="+", default=UNITS, choices=UNITS)
    ap.add_argument("--precisions", nargs="+", default=["fp16", "fp32"], choices=["fp16", "fp32"])
    ap.add_argument("--photos", type=int, default=4, help="number of benchmark photos to compare on")
    ap.add_argument("--variants", nargs="+", default=None, help="variant names to build (default: all)")
    ap.add_argument("--coreml", type=Path, default=REPO / "coreml")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "diag")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    sam = load_sam()
    canvases = load_canvases(args.photos)
    for step in [args.only] if args.only else ["ranges", "parts", "variants"]:
        log(f"\n===== {step} =====")
        try:
            if step == "ranges":
                run_ranges(sam, canvases, args.out)
            elif step == "parts":
                run_parts(sam, canvases, args.coreml, args.out, args.units, args.precisions)
            else:
                run_variants(sam, canvases, args.coreml, args.out, args.units, args.variants)
        except Exception:
            log(f"step {step} stopped with an error:")
            traceback.print_exc()


if __name__ == "__main__":
    main()
