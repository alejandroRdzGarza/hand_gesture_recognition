# Multi-Task RGB-D Hand Gesture Understanding with Semi-Supervised Pseudo-Labelling

Joint hand detection, segmentation, and gesture classification from single RGB-D frames.
Four model variants are trained and evaluated: **Baseline**, **Baseline+Pseudo-Labelling**, **V2 (Innovation)**, **V2+Pseudo-Labelling**.

---

## Project Structure

```
.
├── README.md
├── requirements.txt
├── dataset/
│   └── 25037778_Rodriguez/           # Training and test data
├── weights/
│   ├── best_baseline/                # V1 Stage 1 checkpoint directory
│   ├── best_baseline_semi.pth        # V1+PL Stage 2 checkpoint
│   ├── best_model_v2.pth             # V2 Stage 1 checkpoint
│   └── best_model_semi_v2.pth        # V2+PL Stage 2 checkpoint
├── results/                          # Figures, loss curves, confusion matrices, logs
│   ├── loss_curve.png
│   ├── loss_curve_v2.png
│   ├── loss_curve_semi.png
│   ├── confusion_matrix_v1.png
│   ├── confusion_matrix_v1_pl.png
│   ├── confusion_matrix_v2.png
│   ├── confusion_matrix_v2_pl.png
│   ├── training_log.txt
│   ├── training_log_semi.txt
│   └── ...                           # Qualitative visualisations
└── src/
    ├── baseline_model.py             # V1 baseline architecture
    ├── model_v2.py                   # V2 dual-stream gated fusion + FPN architecture
    ├── dataloader.py                 # Dataset loaders and collate functions
    ├── utils.py                      # Losses, metrics, bounding box helpers
    ├── utilities/                    # Additional utility modules
    ├── train.py                      # Stage 1 training — V1
    ├── train_v2.py                   # Stage 1 training — V2
    ├── train_baseline_semi.py        # Stage 2 semi-supervised fine-tuning — V1+PL
    ├── train_v2_semi.py              # Stage 2 semi-supervised fine-tuning — V2+PL
    ├── pseudo_label_baseline.py      # Pseudo-label generation for V1
    ├── pseudo_label_v2.py            # Pseudo-label generation for V2
    ├── eval_baseline.py              # Evaluation for V1 on validation set
    ├── eval_v2.py                    # Evaluation for V2 on validation set
    ├── test_baseline_eval.py         # Evaluation for V1 on test set
    ├── test_eval_v2.py               # Evaluation for V2 on test set
    └── test_dataset.py               # Test set dataloader
```

---

## Setup

Python 3.9+ is required.

```bash
pip install -r requirements.txt
```

All scripts should be run from the **`src/`** directory:

```bash
cd src
```

---

## Training

### Stage 1 — Baseline (V1)

Trains on fully annotated frames using a single shared encoder with concatenated RGB-D input.
Detection loss is disabled for the first 5 epochs to stabilise early training.

```bash
python train.py
```

- Checkpoint: `weights/best_baseline/`
- Loss curve: `results/loss_curve.png`

---

### Stage 1 — Improved Architecture (V2)

Trains using a dual-stream encoder with gated RGB-depth fusion, an FPN neck,
and a soft-argmax detection head.

```bash
python train_v2.py
```

- Checkpoint: `weights/best_model_v2.pth`
- Loss curve: `results/loss_curve_v2.png`

---

### Stage 2 — Semi-Supervised Fine-Tuning

**Step 1** — Generate pseudo-labels from the Stage 1 model.
Frames are accepted only when classification confidence ≥ 0.80 and
segmentation certainty ≥ 0.85 are simultaneously satisfied.

For V1:
```bash
python pseudo_label_baseline.py
```

For V2:
```bash
python pseudo_label_v2.py
```

**Step 2** — Fine-tune with the combined annotated + pseudo-labelled dataset.
Pseudo-labelled samples are down-weighted by 0.6. Detection loss is disabled
for the first 3 epochs of Stage 2.

For V1+PL:
```bash
python train_baseline_semi.py
```

- Checkpoint: `weights/best_baseline_semi.pth`

For V2+PL:
```bash
python train_v2_semi.py
```

- Checkpoint: `weights/best_model_semi_v2.pth`
- Loss curve: `results/loss_curve_semi.png`

---

## Evaluation

### Validation set

For V1:
```bash
python eval_baseline.py
```

For V2:
```bash
python eval_v2.py
```

### Test set

For V1:
```bash
python test_baseline_eval.py
```

For V2:
```bash
python test_eval_v2.py
```

## Hardware

Trained on an NVIDIA RTX 4070 Ti (16 GB VRAM), CUDA 13.1, PyTorch 2.10 / Python 3.9.
Local development used an Apple MacBook Pro with MPS acceleration.
All training scripts auto-select `cuda` → `mps` → `cpu`.