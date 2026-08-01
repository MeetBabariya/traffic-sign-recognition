# 🚦 German Traffic Sign Recognition (GTSRB)

A **computer-vision deep-learning** project: a convolutional neural network (PyTorch)
that classifies German traffic signs into **43 categories** — the kind of perception
model that powers driver-assistance and autonomous-driving systems.

Trained end-to-end on the **GTSRB** (German Traffic Sign Recognition Benchmark) dataset,
with a data pipeline, training loop, evaluation, single-image inference, and a Streamlit
demo.

---

## Why this project

Traffic-sign recognition is a classic, safety-critical **ADAS / autonomous-driving**
perception task. This project implements the full workflow an ML engineer owns —
**data → augmentation → CNN → training → evaluation → deployment** — on a real,
well-known benchmark, rather than a toy dataset.

## Results

| Metric | Value |
|--------|-------|
| **Test accuracy** | **97.66%** |
| Classes | 43 |
| Model | Compact CNN (~676K params) |
| Input | 32×32 RGB |
| Training | 8 epochs, CPU |

Test accuracy over 8 epochs: 90.4% → 94.4% → 96.8% → 97.4% → **97.7%**.
*(Trained on CPU; accuracy improves further with a GPU and more epochs.)*

## How it works

```
GTSRB images ──▶ resize + augment ──▶  CNN (3 conv blocks) ──▶ 43-class softmax
 (torchvision)   (rotation, jitter)     BatchNorm + Dropout       ▲
                                                                  │
                            upload an image ──▶ predict top-3 ────┘  (Streamlit demo)
```

- **Data** (`src/data.py`) — loads GTSRB via `torchvision.datasets.GTSRB`, applies
  train-time augmentation (rotation, colour jitter) and normalization.
- **Model** (`src/model.py`) — a compact 3-block CNN with BatchNorm and Dropout,
  small enough to train on CPU.
- **Training** (`src/train.py`) — Adam + step LR schedule, saves the best checkpoint
  and writes metrics to `models/metrics.json`.
- **Inference** (`src/predict.py`) — top-k prediction for a single image.
- **Demo** (`app.py`) — Streamlit app: upload a sign, see the prediction and confidence.

## Tech stack

| Layer        | Choice                          |
|--------------|---------------------------------|
| Framework    | **PyTorch** + torchvision       |
| Model        | Custom CNN (BatchNorm, Dropout) |
| Dataset      | **GTSRB** (43 classes)          |
| Demo         | **Streamlit**                   |

## Quickstart

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Train (downloads GTSRB automatically on first run)
python -m src.train --epochs 8

# 3a. Classify a single image
python -m src.predict path/to/sign.png

# 3b. …or launch the web demo
streamlit run app.py
```

## Project structure

```
traffic-sign-recognition/
├── app.py              # Streamlit demo
├── src/
│   ├── classes.py      # 43 GTSRB class names
│   ├── model.py        # CNN architecture + normalization constants
│   ├── data.py         # GTSRB loading + augmentation
│   ├── train.py        # training loop, checkpointing, metrics
│   └── predict.py      # single-image inference
├── models/             # trained checkpoint + metrics.json
└── requirements.txt
```

## Design decisions

- **Compact CNN over a huge pretrained backbone.** GTSRB signs are small and visually
  distinct; a lightweight CNN reaches high accuracy and trains on CPU, which keeps the
  project reproducible without a GPU.
- **Augmentation matters.** Rotation and colour jitter simulate real-world capture
  conditions (angle, lighting) and improve generalization on the test set.
- **Deployable, not just a notebook.** The trained model ships with the repo and drives
  a live Streamlit demo.

## Possible extensions

- Transfer learning with a ResNet backbone for higher accuracy
- Per-class precision/recall + confusion matrix analysis
- Grad-CAM visualizations to see what the model attends to
- Export to ONNX / TorchScript for edge deployment

---

*Built by [Meet Babariya](https://github.com/MeetBabariya). Dataset: [GTSRB](https://benchmark.ini.rub.de/gtsrb_news.html).*
