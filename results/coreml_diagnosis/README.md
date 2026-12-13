# Why the 16-bit model only works on CPU + GPU

Run on a Mac, Nov 30 and Dec 1. Scores are mIoU with 1 click, on the 500 val photos.

## What we found

- PyTorch scores 57.9. Core ML 16-bit scores 58.1 on CPU + GPU, 47.9 on CPU only, and 5.7 with all chips.
- In 32-bit, Core ML matches PyTorch on every setting. So the conversion is fine.
- The decoder is fine in 16-bit. The problem is in the encoder.

## Where it breaks

- We gave each part of the encoder the same input PyTorch gave it, and compared the outputs.
- Stages 0 to 2 match on every chip.
- Stages 3 and 4 go wrong on the CPU and on the Neural Engine.
- It is not overflow. The largest number in the encoder is 1,604, and 16-bit holds up to 65,504.
- The trouble is the last layer of each block in stages 3 and 4, ten layers in all.
- Each one feeds a BatchNorm that multiplies by up to 320, rounding errors included.

## How we know

- We kept only those ten layers in 32-bit and left the rest in 16-bit. That file is 80 MB.
- On CPU only it scores 58.0 again.

## What we do

- We use the 16-bit model on CPU + GPU.

## The files

- `parts_*.csv`: each part of the encoder against PyTorch, for each chip setting.
- `variants.csv`: encoders with some layers kept in 32-bit.
- `ranges.csv`: how large the numbers get.
- `prune_exact.csv`: a check that the pruning code removes exactly the channels it ranks.
- `iou_*.summary.json`: accuracy on the first 100 or 50 photos.
- The 500-photo scores are one folder up, in `results/*_coreml_val_*.jsonl`.

## Run it again

```bash
python export/export_coreml.py --out coreml --per-stage
python scripts/overnight_queue.py                   # the diagnosis, about 90 minutes
python scripts/overnight_queue.py --plan fullval    # the 500-photo scores, about 1.5 hours
```
