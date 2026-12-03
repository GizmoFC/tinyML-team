# TEAM: Tap and Edit Anything Model

We shrink the EfficientViT-SAM-L0 model and run it on an iPhone.
You tap an object in a photo, and the phone finds it.

## Results

- **Same accuracy on Apple chips:** 58.1, original 57.9 (mIoU, 1 click).
- **8-bit weights:** 59 MB down to 40 MB. Same accuracy.
- **Pruned + 8-bit:** 26 MB. Loses about 3 points with 1 click.
- **iPhone 17 Pro Max:** first mask in 18 ms of model time. It was 110 ms.

Always run the model on **CPU + GPU**. Other settings lose accuracy.

## Set up

```bash
git clone --recurse-submodules https://github.com/GizmoFC/tinyML-team && cd tinyML-team
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
scripts/setup_assets.sh            # L0 weights + COCO val2017 (~1 GB). Add --train for the 2,000 train images
```

- Use Python 3.11, 3.12 or 3.13.
- Use torch 2.7.

## Run

```bash
# 1. make the Core ML files
python export/export_coreml.py --out coreml --per-stage

# 2. make an 8-bit copy of the encoder
python export/quantize_coreml.py coreml/L0_encoder_fp16.mlpackage

# 3. check accuracy on a Mac
python -m team_sam.evaluate --split val --backend coreml \
  --encoder coreml/L0_encoder_fp16.mlpackage --decoder coreml/L0_decoder_fp16.mlpackage \
  --compute-units CPU_AND_GPU --out results/fp16_coreml_val_CPU_AND_GPU.jsonl
```

## Folders

- `team_sam/`: the Python library
- `export/`: makes the Core ML files
- `scripts/`: scans and summaries
- `ios/TEAM/`: the demo app
- `ios/TEAMBench/`: the timing app
- `results/`: all the numbers
- `splits/`: the frozen photo lists. Do not regenerate them.

## More

- The demo app: `ios/TEAM/README.md`
- Everything else: `docs/details.md`
