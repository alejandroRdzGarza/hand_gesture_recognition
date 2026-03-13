# visualize_predictions.py
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2

from model import HandGestureMultiTaskNet
from dataloader import build_annotated_train_val_loaders
from utils import cxcywh_to_xyxy, masks_to_boxes

# ----------------------------
# Helper functions
# ----------------------------
def to_cv2_image(img):
    """
    Converts a torch image to OpenCV-compatible numpy image
    """
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu()

        # If CHW → HWC
        if img.ndim == 3 and img.shape[0] in (1, 3):
            img = img.permute(1, 2, 0)

        img = img.numpy()

    # If float → uint8
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)

    # Ensure contiguous memory
    img = np.ascontiguousarray(img)

    return img

def denorm_img(img):
    """Tensor (3,H,W) → uint8 (H,W,3)"""
    img = img.permute(1, 2, 0).cpu().numpy()
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def draw_box(img, box, color, label=None):
    """
    box: (x1,y1,x2,y2) normalized [0,1]
    """
    h, w, _ = img.shape

    scale = torch.tensor(
        [w, h, w, h],
        device=box.device,
        dtype=box.dtype
    )

    x1, y1, x2, y2 = (box * scale).int().cpu().tolist()

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if label is not None:
        cv2.putText(
            img, label, (x1, max(y1 - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )
    return img


# ----------------------------
# Main visualization
# ----------------------------
def visualize():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Load data
    _, val_loader = build_annotated_train_val_loaders(
        "dataset/RGB_depth_annotations/",
        batch_size=1
    )

    # Load model
    model = HandGestureMultiTaskNet(num_classes=10).to(device)
    model.load_state_dict(torch.load("weights/best_model.pth", map_location=device))
    model.eval()

    gesture_names = [
        "call", "dislike", "like", "ok", "one",
        "palm", "peace", "rock", "stop", "three"
    ]

    for batch in val_loader:
        rgb = batch["rgb"].to(device)          # (1,3,H,W)
        depth = batch["depth"].to(device)
        mask_gt = batch["masks"].to(device)    # (1,1,H,W)
        label_gt = batch["labels"].item()

        x = torch.cat([rgb, depth], dim=1)

        with torch.no_grad():
            out = model(x)

        # Predictions
        mask_pred = torch.sigmoid(out["masks"])[0, 0] > 0.5
        # Threshold predicted mask
        mask_probs = torch.sigmoid(out["masks"])
        mask_bin = (mask_probs > 0.5).float()
        # Derive boxes from masks
        box_pred = masks_to_boxes(mask_bin)[0]
        box_gt = masks_to_boxes(mask_gt)[0]

        cls_pred = out["classes"].argmax(dim=1).item()

        # Prepare image
        img = denorm_img(rgb[0])
        img = to_cv2_image(img)
        

        # Overlay GT mask (green)
        img[mask_gt[0, 0].bool().cpu()] = [0, 255, 0]

        # Overlay predicted mask (red)
        img[mask_pred.cpu()] = [255, 0, 0]

        # Draw boxes
        img = draw_box(img, box_gt, (0, 255, 0), "GT")
        img = draw_box(img, box_pred, (255, 0, 0), "Pred")

        # Plot
        plt.figure(figsize=(8, 6))
        plt.imshow(img)
        plt.axis("off")
        plt.title(
            f"GT: {gesture_names[label_gt]} | "
            f"Pred: {gesture_names[cls_pred]}"
        )
        plt.show()

        key = input("Press Enter for next sample, q to quit: ")
        if key.lower() == "q":
            break


if __name__ == "__main__":
    visualize()