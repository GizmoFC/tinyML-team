# Xcode timing on an iPhone 17 Pro Max (Dec 2)

Each folder is one run of Xcode's Performance test on one model file. iOS 27.2.1, screen on.
Times are the median.

- Stock encoder on CPU + GPU: 17.7 ms. Pruned: 15.6 ms. Pruned + 8-bit: 15.1 ms.
- Stock encoder on CPU only: 36.9 ms.
- Stock decoder: 92.8 ms. It runs entirely on the CPU.
- 2-point decoder: 3.3 ms. It runs on the GPU.
- All chips allowed: 17.6 ms, and no operation ran on the Neural Engine in this test.
  Inside an app it is different, see `../iphone_in_app`.
- CPU + Neural Engine: 562 ms. Everything fell back to the CPU.

## The files

- `1_baseline` is the stock encoder, `2_pruned` and `3_pruned_8bit` the compressed ones.
- `4_decoder` is the stock decoder, `11_decoder_fixed2` the 2-point one.
- `summary.csv` has one line per run.
- `python scripts/summarize_iphone_timing.py` rebuilds it. It also removes the serial number and
  the phone's name from new reports.
- `screen_off/` holds three runs made with the screen off. Don't use them.
