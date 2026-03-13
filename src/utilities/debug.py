import torch
import matplotlib.pyplot as plt
from dataloader import build_train_val_loaders
from model import HandGestureMultiTaskNet
from utils import cxcywh_to_xyxy, bbox_iou


def debug_batch(batch):
    print("\n========== BATCH SANITY CHECK ==========\n")

    rgb = batch["rgb"]
    depth = batch["depth"]
    boxes = batch["boxes"]
    masks = batch["masks"]
    labels = batch["labels"]
    has_seg = batch["has_seg"]

    print("RGB:", rgb.shape, rgb.dtype, rgb.min().item(), rgb.max().item())
    print("DEPTH:", depth.shape, depth.dtype, depth.min().item(), depth.max().item())
    print("BOXES:", boxes.shape, boxes.min().item(), boxes.max().item())
    print("MASKS:", masks.shape, masks.dtype, masks.min().item(), masks.max().item())
    print("LABELS:", labels.shape, labels.dtype, labels.min().item(), labels.max().item())
    print("HAS_SEG:", has_seg.shape, has_seg.dtype, has_seg.sum().item())

    # --- Hard assertions (fail fast) ---
    assert rgb.shape[1] == 3
    assert depth.shape[1] == 1
    assert masks.shape[1] == 1

    assert rgb.dtype == torch.float32
    assert depth.dtype == torch.float32
    assert masks.dtype == torch.float32

    assert boxes.min() >= 0.0 and boxes.max() <= 1.0, \
        "Boxes must be normalized XYXY in [0,1]"

    assert masks.max() <= 1.0, \
        "Masks look like 0–255, must be {0,1}"

    print("\n✅ Batch format OK")


def debug_model_forward(model, batch, device):
    print("\n========== MODEL FORWARD CHECK ==========\n")

    rgb = batch["rgb"].to(device)
    depth = batch["depth"].to(device)
    boxes_gt = batch["boxes"].to(device)
    masks_gt = batch["masks"].to(device)
    labels = batch["labels"].to(device)
    has_seg = batch["has_seg"]

    x = torch.cat([rgb, depth], dim=1)

    with torch.no_grad():
        outputs = model(x)

    pred_boxes = cxcywh_to_xyxy(outputs["boxes"])

    print("Pred boxes (xyxy):", pred_boxes[0])
    print("GT boxes:          ", boxes_gt[0])
    print("IoU:", bbox_iou(pred_boxes[:1], boxes_gt[:1]).item())

    print("Pred class probs:", outputs["classes"][0].softmax(dim=0))
    print("GT label:", labels[0].item())

    if has_seg[0]:
        pred_mask = torch.sigmoid(outputs["masks"][0, 0]).cpu()
        gt_mask = masks_gt[0, 0].cpu()
        img = rgb[0].permute(1, 2, 0).cpu()

        plt.figure(figsize=(12, 4))

        plt.subplot(1, 3, 1)
        plt.title("RGB")
        plt.imshow(img)
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.title("GT Mask")
        plt.imshow(img)
        plt.imshow(gt_mask, alpha=0.5)
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.title("Pred Mask")
        plt.imshow(img)
        plt.imshow(pred_mask, alpha=0.5)
        plt.axis("off")

        plt.show()

    print("\n✅ Model forward OK")


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    root_dir = "dataset/RGB_depth_annotations/"
    train_loader, _ = build_train_val_loaders(root_dir)

    batch = next(iter(train_loader))

    debug_batch(batch)

    model = HandGestureMultiTaskNet(num_classes=10).to(device)
    debug_model_forward(model, batch, device)


if __name__ == "__main__":
    main()