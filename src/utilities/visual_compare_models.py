# visualize_predictions.py
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2

from model import HandGestureMultiTaskNet
from model_v2 import HandGestureMultiTaskNetV2
from dataloader import build_test_loader
from utils import cxcywh_to_xyxy, masks_to_boxes

# ----------------------------
# Model registry
# ----------------------------
MODELS = {
    "best_model_v1": {
        "class": HandGestureMultiTaskNet,
        "kwargs": {"num_classes": 10},
        "weights": "weights/best_model_v1.pth",
        "version": "v1",
    },
    "best_model_v2": {
        "class": HandGestureMultiTaskNetV2,
        "kwargs": {"num_classes": 10},
        "weights": "weights/best_model_v2.pth",
        "version": "v2",
    },
    "best_model_semi_v1": {
        "class": HandGestureMultiTaskNet,
        "kwargs": {"num_classes": 10},
        "weights": "weights/best_model_semi_v1.pth",
        "version": "v1",
    },
    "best_model_semi_v2": {
        "class": HandGestureMultiTaskNetV2,
        "kwargs": {"num_classes": 10},
        "weights": "weights/best_model_semi_v2.pth",
        "version": "v2",
    },
}

GESTURE_NAMES = [
    "call", "dislike", "like", "ok", "one",
    "palm", "peace", "rock", "stop", "three"
]

# ----------------------------
# Helper functions
# ----------------------------
def denorm_img(img):
    """Tensor (3,H,W) → uint8 (H,W,3)"""
    img = img.permute(1, 2, 0).cpu().numpy()
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def draw_box(img, box, color, label=None):
    """box: (x1,y1,x2,y2) normalised [0,1]"""
    h, w, _ = img.shape
    scale = torch.tensor([w, h, w, h], dtype=box.dtype)
    x1, y1, x2, y2 = (box.cpu() * scale).int().tolist()
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if label:
        cv2.putText(img, label, (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def load_model(name, device):
    cfg = MODELS[name]
    model = cfg["class"](**cfg["kwargs"]).to(device)
    state = torch.load(cfg["weights"], map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  ⚠ [{name}] Missing keys: {missing}")
    if unexpected:
        print(f"  ⚠ [{name}] Unexpected keys: {unexpected}")
    model.eval()
    return model


def run_inference(model, version, rgb, depth, mask_gt):
    """Run inference and return mask_pred, box_pred, cls_pred."""
    x = torch.cat([rgb, depth], dim=1)

    with torch.no_grad():
        out = model(x)

    mask_pred = (torch.sigmoid(out["masks"]) > 0.5).float()
    cls_pred  = out["classes"].argmax(dim=1).item()

    if version == "v1":
        # v1: derive box from predicted mask
        box_pred = masks_to_boxes(mask_pred)[0]
    else:
        # v2: box predicted directly, convert cx/cy/w/h → x1/y1/x2/y2
        box_pred = cxcywh_to_xyxy(out["boxes"])[0]

    return mask_pred[0, 0], box_pred, cls_pred


def render_overlay(rgb, mask_gt, mask_pred, box_gt, box_pred, title):
    """Overlay masks and boxes on a copy of the image, return RGB numpy array."""
    img = np.ascontiguousarray(denorm_img(rgb[0]))

    # GT mask: green, predicted mask: red
    img[mask_gt[0, 0].bool().cpu()] = [0, 255, 0]
    img[mask_pred.bool().cpu()]      = [255, 0, 0]

    img = draw_box(img, box_gt,   (0, 255, 0), "GT")
    img = draw_box(img, box_pred, (255, 0, 0), "Pred")

    return img


# ----------------------------
# Main visualization
# ----------------------------
def visualize():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading models...")
    models = {name: load_model(name, device) for name in MODELS}

    test_loader = build_test_loader("dataset/COMP0248_Test_data_23/", batch_size=1)

    for batch in test_loader:
        rgb      = batch["rgb"].to(device)
        depth    = batch["depth"].to(device)
        mask_gt  = batch["masks"].to(device)
        label_gt = batch["labels"].item()
        box_gt   = masks_to_boxes(mask_gt)[0]

        fig, axes = plt.subplots(1, 4, figsize=(22, 5))
        fig.suptitle(f"Ground Truth: {GESTURE_NAMES[label_gt]}", fontsize=13, fontweight="bold")

        for ax, (name, model) in zip(axes, models.items()):
            version = MODELS[name]["version"]
            mask_pred, box_pred, cls_pred = run_inference(
                model, version, rgb, depth, mask_gt
            )
            img = render_overlay(rgb, mask_gt, mask_pred, box_gt, box_pred, name)

            correct = "✓" if cls_pred == label_gt else "✗"
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(
                f"{name}\nPred: {GESTURE_NAMES[cls_pred]} {correct}",
                fontsize=9
            )

        plt.tight_layout()
        plt.show()

        key = input("Enter = next sample, q = quit: ")
        if key.lower() == "q":
            break


if __name__ == "__main__":
    visualize()