# iPhone results: stock FP16 vs 8-bit encoder (Dec 2)

iPhone 17 Pro (iPhone18,1), iOS 26.6.2, TEAMBench Release build (`ios/TEAMBench/`), 20 bench photos,
30 timed passes per setting (600 samples per number). Both encoders use the same FP16 decoder.

**Files:**
- **Raw CSVs** (`bench_*.csv`): the first line of each records the settings.
- **`summary.csv`:** p50 / p95 for every run, compute unit and metric.
- **`comparison.csv`:** 8-bit minus FP16, pooling repeated runs.
- **`memory.csv`:** memory measurements.
- **`accuracy.csv`:** each compute unit's output compared with CPU + GPU.

Regenerate the tables with `.venv/bin/python scripts/summarize_iphone_bench.py`.

| Run | Time (UTC) | Compute units | Warm-up | Accuracy check | Thermal at end |
|---|---|---|---|---|---|
| 1 | 16:42 FP16, 17:03 8-bit | CPU, CPU+GPU, All | 5 | no | fair |
| 2 | 18:55 FP16, 19:06 8-bit | CPU+GPU | 15 | yes | nominal / fair |
| 3 | 19:13 FP16, 19:21 8-bit | CPU+GPU | 15 | off (memory run, old app) | fair |
| 4 | 19:29 FP16, 19:37 8-bit | CPU+GPU | 15 | off (memory run, fixed app) | nominal / fair |

## Result

- **Speed: no difference.** The 8-bit encoder runs at the same speed as FP16 on CPU + GPU (the team
  setting), the same in all 4 runs: 22.4 ms p50 / 22.5 ms p95 for both.
- **Memory: no benefit, and possibly a higher peak.**
  - **After loading:** about the same for both models.
  - **Peak:** in the one clean run with the fixed app, 8-bit peaked about 100 MB higher than FP16
    (376 vs 271 MB).
  - **Likely reason:** on the GPU, the phone appears to expand the 8-bit weights back to 16-bit,
    holding both copies briefly while it does. That would also explain why there's no speedup.
  - **Caveat:** this is one run per model, so it needs a repeat before it goes in the report.
- **File size:** 40.2 vs 58.7 MB (31% smaller).
- **Accuracy:** within 0.4 points of FP16 on 100 val images (Mac,
  `../quant_sensitivity/validation_100img/`). On the phone, both models give exactly the same output on
  CPU + GPU when run twice (accuracy check = 1.000).
- **Neural Engine ("All") is not used:** FP16 gives badly wrong output on it (`../coreml_diagnosis/`),
  so the team uses CPU + GPU. Its run-1 latencies are in the CSVs but don't count.
- **The decoder dominates first-mask time:** about 80–90 of 104–114 ms (see "Why the decoder is slow").

## Latency on CPU + GPU (ms, p50 / p95)

| Run | Encoder | encoder | decoder | first mask | repeat prompt | model load |
|---|---|---|---|---|---|---|
| 1 | FP16 | 22.4 / 22.6 | 89.3 / 93.3 | 113.7 / 117.8 | 93.3 / 94.8 | 618 |
| 1 | 8-bit | 22.4 / 22.5 | 90.1 / 93.5 | 114.3 / 117.9 | 93.6 / 95.0 | 376 |
| 2 | FP16 | 22.4 / 22.5 | 80.3 / 86.1 | 104.5 / 110.6 | 83.2 / 87.6 | 167 |
| 2 | 8-bit | 22.4 / 22.6 | 88.9 / 94.2 | 113.2 / 118.5 | 93.1 / 100.3 | 190 |
| 3 | FP16 | 22.4 / 22.5 | 83.0 / 87.2 | 107.1 / 111.2 | 86.0 / 87.9 | 266 |
| 3 | 8-bit | 22.4 / 22.5 | 83.0 / 86.9 | 107.2 / 111.0 | 86.0 / 88.3 | 240 |
| 4 | FP16 | 22.5 / 22.6 | 85.0 / 90.1 | 109.3 / 114.4 | 87.1 / 91.2 | 644 |
| 4 | 8-bit | 22.4 / 22.5 | 85.0 / 91.4 | 109.1 / 115.4 | 86.6 / 90.5 | 440 |

- **Encoder time is steady:** within 0.1 ms across all eight runs. That includes run 4 with the memory
  fix, so the fix didn't change timing.
- **First-mask differences come from the decoder:** it is the identical file in every run, runs on the
  CPU, and varies by up to 10 ms between runs (80–90 ms). Over 4 runs each, the runs of the two encoders
  overlap ("runs overlap" in `comparison.csv`), so there is no real first-mask difference.
- **Model load is noisy:** it's one sample per run, and the first load after installing includes Core
  ML's compilation (run 1).

## Memory (MB, app physical footprint = what iOS counts against the app's limit)

Memory runs use a fresh app launch, CPU + GPU only, accuracy check off.

**Run 4, fixed app (use these):**

| Encoder | Before loading | After loading | End of run | **Peak** |
|---|---|---|---|---|
| FP16 | 21 | 181 | 250 | **271** |
| 8-bit | 23 | 178 | 271 | **376** |

- **Loading the models adds about the same for both** (160 vs 155 MB). Run 3 showed 8-bit 19 MB lower
  after loading (154 vs 135 MB added), so that difference was within run-to-run noise.
- **The 8-bit peak was about 100 MB higher.** A likely explanation: on the GPU, Core ML expands the
  8-bit weights to 16-bit and briefly holds both copies. If so, 8-bit weights save file size but not
  memory while running, and also give no speedup, which matches the timings.
- **This is one run per model.** Repeat the pair once before reporting the peak difference.
- **Memory grows by 70–90 MB after loading** (from "after loading" to "end of run") for both models, as
  Core ML sets up its working buffers on the first predictions.

**Why runs 2–3 aren't used:** the old app never freed each photo's outputs and mask images during its
700-pass loop, so the peak reached about 1.3 GB, which says nothing about the model. The fix (each
photo's work in its own `autoreleasepool { }`, Dec 2) brought it down to 271–376 MB with unchanged
timing. Run 2 also had the accuracy check on.

## Why the decoder is slow (found Dec 2, on the Mac)

`export/export_coreml.py` exports the decoder with a flexible point count (`RangeDim`, 1–16 points).
- **Flexible shape keeps it on the CPU:** Core ML can't run a flexible-shape model on the GPU or Neural
  Engine, so all 216 decoder ops run on the CPU whatever compute units are chosen. That is why decoder
  time is the same for CPU only and CPU + GPU, on the Mac and on the phone.
- **A fixed shape fixes it:** the same decoder with a fixed point count runs entirely on the GPU, at
  7.6 ms instead of 83.5 ms on the Mac.
- **Things that do not fix it:**
  - **Enumerated shapes** (a list of allowed sizes 1–16): still all CPU, about 93 ms.
  - **Padding unused slots** with label -1 to one fixed size: changes the masks substantially (mask IoU
    against the current decoder as low as 0.01), so it isn't an option.

**Possible fix:** one fixed-shape decoder per point count actually used, e.g. as one multifunction model
that shares the weights. The decoder math doesn't change, so accuracy should stay the same. It applies
to every encoder variant. Not done yet: it touches the export script, the app and the Core ML eval
backend.
