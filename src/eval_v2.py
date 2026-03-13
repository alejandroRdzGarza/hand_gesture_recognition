import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import numpy as np
from tqdm import tqdm

from utils import bbox_iou, mask_iou, DiceCoeff, macro_f1, confusion
from model_v2 import HandGestureMultiTaskNetV2
from dataloader import build_annotated_train_val_loaders
from utils import masks_to_boxes

GESTURE_NAMES = [
    "G01_call", "G02_dislike", "G03_like", "G04_ok", "G05_one",
    "G06_palm", "G07_peace", "G08_rock", "G09_stop", "G10_three"
]


@torch.no_grad()
def evaluate_model(model, dataloader, device):
    model.eval()
    dice = DiceCoeff()

    det_ious  = []
    det_accs  = []
    seg_ious  = []
    seg_dices = []
    cls_top1  = []
    cls_f1    = []
    all_preds  = []
    all_labels = []

    for batch in tqdm(dataloader, desc="Evaluating"):
        rgb      = batch["rgb"].to(device)
        depth    = batch["depth"].to(device)
        masks_gt = batch["masks"].to(device)
        labels   = batch["labels"].to(device)

        # Use GT boxes derived from masks (consistent with training)
        boxes_gt = masks_to_boxes(masks_gt)

        x       = torch.cat([rgb, depth], dim=1)
        outputs = model(x)

        # ── Detection ──────────────────────────────────────────────────────
        mask_probs = torch.sigmoid(outputs["masks"])
        mask_bin   = (mask_probs > 0.5).float()
        pred_boxes = masks_to_boxes(mask_bin)

        ious = bbox_iou(pred_boxes, boxes_gt)
        det_ious.append(ious.mean().item())
        det_accs.append((ious >= 0.5).float().mean().item())

        # ── Segmentation ───────────────────────────────────────────────────
        seg_ious.append(mask_iou(outputs["masks"], masks_gt))
        seg_dices.append(dice(outputs["masks"], masks_gt))

        # ── Classification ─────────────────────────────────────────────────
        preds = outputs["classes"].argmax(dim=1)
        cls_top1.append((preds == labels).float().mean().item())
        cls_f1.append(macro_f1(outputs["classes"], labels))

        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    all_preds  = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    cm         = confusion(all_preds, all_labels)

    metrics = {
        "det_acc@0.5":  sum(det_accs)  / len(det_accs),
        "det_mean_iou": sum(det_ious)  / len(det_ious),
        "seg_mean_iou": sum(seg_ious)  / len(seg_ious),
        "seg_dice":     sum(seg_dices) / len(seg_dices),
        "cls_top1_acc": sum(cls_top1)  / len(cls_top1),
        "cls_macro_f1": sum(cls_f1)    / len(cls_f1),
        "confusion_matrix": cm,
    }
    return metrics


def print_metrics(metrics, split="Val"):
    print(f"\n{'='*50}")
    print(f"  {split} Results")
    print(f"{'='*50}")
    print(f"  Detection  acc@0.5  : {metrics['det_acc@0.5']:.4f}")
    print(f"  Detection  mean IoU : {metrics['det_mean_iou']:.4f}")
    print(f"  Seg        mean IoU : {metrics['seg_mean_iou']:.4f}")
    print(f"  Seg        Dice     : {metrics['seg_dice']:.4f}")
    print(f"  Cls        top-1    : {metrics['cls_top1_acc']:.4f}")
    print(f"  Cls        macro-F1 : {metrics['cls_macro_f1']:.4f}")
    print(f"{'='*50}\n")


def plot_confusion_matrix(cm, save_path="results/confusion_matrix_v2.png"):
    import os
    os.makedirs("results", exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(GESTURE_NAMES)))
    ax.set_yticks(range(len(GESTURE_NAMES)))
    labels_short = [g.split("_")[1] for g in GESTURE_NAMES]
    ax.set_xticklabels(labels_short, rotation=45, ha="right")
    ax.set_yticklabels(labels_short)

    # annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8)

    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.set_title("Confusion Matrix — V2 model")
    fig.tight_layout()
    fig.savefig(save_path)
    print(f"Saved confusion matrix → {save_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    base = "/cs/student/project_msc/2025/rai/jesusr01/object_detection/CW1"

    _, val_loader = build_annotated_train_val_loaders(
        f"{base}/dataset/CW1/dataset/RGB_depth_annotations/"
    )

    model = HandGestureMultiTaskNetV2(num_classes=10).to(device)
    model.load_state_dict(
        torch.load(f"{base}/weights/best_model_semi.pth", map_location=device)
    )

    metrics = evaluate_model(model, val_loader, device)
    print_metrics(metrics, split="Validation")
    plot_confusion_matrix(metrics["confusion_matrix"],
                          save_path=f"{base}/results/confusion_matrix_v2.png")


if __name__ == "__main__":
    main()
