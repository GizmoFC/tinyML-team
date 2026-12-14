# TEAM: Tap and Edit Anything Model

Tap an object in a photo and the phone finds it. Then you edit it. Everything runs on the iPhone.

We make the EfficientViT-SAM-L0 model smaller (channel pruning and 8-bit weights) and run it with Core ML.
Class Final project for MIT 6.5940, Fall 2026.

[Demo video](https://tinyurl.com/TINYML-TEAM-DEMO)

## Results

| Encoder          | Size    | 1 click | 3 clicks | 5 clicks | Box  |
|------------------|---------|---------|----------|----------|------|
| Unpruned, 16-bit | 58.7 MB | 57.8    | 75.9     | 79.7     | 79.8 |
| Unpruned, 8-bit  | 40.2 MB | 57.5    | 76.0     | 79.8     | 79.8 |
| Pruned, 16-bit   | 39.4 MB | 54.0    | 73.7     | 79.1     | 78.8 |
| Pruned, 8-bit    | 25.6 MB | 53.9    | 73.4     | 78.8     | 78.8 |

Accuracy is mIoU on 1,000 COCO photos that we kept aside for the final test.

- 8-bit weights cost almost nothing: 0.3 points with one click.
- Pruning loses less than 1 point with a box or 5 clicks, and 3.7 points with one click.
- On an iPhone 17 Pro Max, the time from a tap to the mask went from 110 ms to 18 ms.
- Most of that comes from the decoder. We export it with a fixed input size, so it runs on the GPU.

![Time to the first mask on an iPhone 17 Pro Max](results/first_mask_time.png)

Run the model on CPU + GPU.

## Set up

```bash
git clone --recurse-submodules https://github.com/GizmoFC/tinyML-team && cd tinyML-team
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
scripts/setup_assets.sh     # downloads the model and the COCO photos, about 1 GB
```

Use Python 3.11, 3.12 or 3.13.

## Run

```bash
./run_all.sh --quick    # 20 photos, about 15 minutes
./run_all.sh            # everything, about 4.5 hours
```

You need a Mac. The results end up in `results/summary.txt`.

## What is in here

- `team_sam/`: the model, the pruning and the scoring
- `export/`: makes the Core ML files and their 8-bit versions
- `scripts/`: the experiments and the graphs
- `ios/TEAM`: the demo app. Tap an object, then edit it. To build it, read `ios/TEAM/README.md`.
- `ios/TEAMBench`: the timing app. It only measures.
- `results/`: every number we report. Start with `results/summary.txt`.
- `docs/details.md`: each step by itself, how we time on the iPhone, and how we score

## Acknowledgments

- Built on [EfficientViT-SAM](https://github.com/mit-han-lab/efficientvit) from the MIT HAN Lab, and the COCO photos.
- We thank Prof. Song Han, Shang Yang, and the 6.5940 teaching staff.

For more details on each step, see [docs/details.md](docs/details.md).
