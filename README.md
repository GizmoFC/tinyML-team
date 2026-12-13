# TEAM: Tap and Edit Anything Model

We make the EfficientViT-SAM-L0 model smaller and run it on an iPhone.
You tap an object in a photo and the phone finds it.

Class project for MIT 6.5940, Fall 2026.

## What we got

- The encoder went from 59 MB to 26 MB.
- First mask on an iPhone 17 Pro Max: 116 ms before, 19 ms now.
- A second tap on the same photo: 96 ms before, 5 ms now.
- Accuracy is the same with a box or with several clicks. With one click it drops about 3 points.

Run the model on CPU + GPU. Other chip settings give wrong masks.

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

## The two apps

- `ios/TEAM` is the demo app. Tap an object, then edit it.
- `ios/TEAMBench` is the timing app. It only measures.

To build the demo app, read `ios/TEAM/README.md`.

## More

Everything else is in `docs/details.md`: each step by itself, how we time on the iPhone, and how we score.
