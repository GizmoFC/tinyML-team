# Timing inside an app (Dec 13)

Four runs of the timing app (`ios/TEAMBench`) on an iPhone 17 Pro Max, iOS 27.2.1.
Each number is the median of 600 samples, in ms.

"First mask" is a new photo to a mask ready to show. "Second tap" is another tap on the same photo.

## On CPU + GPU

- Run A, stock models: first mask 116, second tap 96.
- Run B, with the 2-point decoder: first mask 21, second tap 5.
- Run C, with the pruned + 8-bit encoder too: first mask 19, second tap 5.
- Peak memory: 215 MB in run B, 220 MB in run C. Compression does not lower it.

## With all chips allowed (run D)

- It is faster: first mask 15, second tap 4.
- But the masks are wrong. They overlap the CPU + GPU masks by only 6%, on the same 20 photos.
- Xcode's own test of this setting showed no Neural Engine use (`../iphone_timing`).
  In the app it gives wrong masks, so we go by the app.
- So use CPU + GPU.

## The files

- `bench_L0_encoder_fp16_2026-12-13T21-12-10Z.csv`: run A. It also has CPU only and all chips.
- `bench_L0_encoder_fp16_2026-12-13T21-16-35Z.csv`: run B.
- `bench_L0_pruned_w8_2026-12-13T21-20-26Z.csv`: run C. `L0_pruned_w8` is a short name for
  `L0_stage4-50_stage3-25_neck-25_encoder_w8`.
- `bench_L0_encoder_fp16_2026-12-13T21-24-24Z.csv`: run D.
- The first line of each file has the phone, the models and the settings.

## Encoder time

The same stock encoder takes 23 ms in run A and 15 ms in run B.
Run A has the slow decoder. Run B has the fast one.
