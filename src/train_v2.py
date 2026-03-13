#train_v2.py
import os
import matplotlib
matplotlib.use('Agg')  # no display needed on server

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from model_v2 import HandGestureMultiTaskNetV2
from dataloader import build_annotated_train_val_loaders
from visualise import RealTimeLossPlot
from utils import cxcywh_to_xyxy, bbox_iou, masks_to_boxes, FocalLoss


# ── Losses ─────────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets):
        probs  = torch.sigmoid(logits).view(logits.size(0), -1)
        targets = targets.view(targets.size(0), -1)
        intersection = (probs * targets).sum(dim=1)
        union = probs.sum(dim=1) + targets.sum(dim=1)
        return (1 - ((2. * intersection + self.eps) / (union + self.eps))).mean()


def compute_depth_gradient(depth):
    gx = depth[:, :, :, 1:] - depth[:, :, :, :-1]
    gy = depth[:, :, 1:, :] - depth[:, :, :-1, :]
    gx = nn.functional.pad(gx, (0, 1, 0, 0))
    gy = nn.functional.pad(gy, (0, 0, 0, 1))
    grad = torch.sqrt(gx ** 2 + gy ** 2)
    return grad / (grad.max() + 1e-6)


def depth_weighted_bce_loss(mask_logits, mask_gt, depth, alpha=2.0):
    bce    = nn.functional.binary_cross_entropy_with_logits(mask_logits, mask_gt, reduction="none")
    weight = 1.0 + alpha * compute_depth_gradient(depth)
    return (weight * bce).mean()


# ── Metric helpers ─────────────────────────────────────────────────────────────

def compute_seg_iou(mask_logits, mask_gt):
    """Mean IoU over batch (binary)."""
    pred = (torch.sigmoid(mask_logits) > 0.5).float()
    intersection = (pred * mask_gt).sum(dim=(1, 2, 3))
    union        = pred.sum(dim=(1, 2, 3)) + mask_gt.sum(dim=(1, 2, 3)) - intersection
    return (intersection / (union + 1e-6)).mean().item()


def compute_det_iou(pred_boxes, gt_boxes):
    """Mean bbox IoU over batch."""
    return bbox_iou(pred_boxes, gt_boxes).mean().item()


def compute_det_acc(pred_boxes, gt_boxes, threshold=0.5):
    """Fraction of samples with bbox IoU >= threshold."""
    return (bbox_iou(pred_boxes, gt_boxes) >= threshold).float().mean().item()


# ── Train ──────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device,
                    lambda_det=1.0, lambda_seg=1.0, lambda_cls=1.0):
    model.train()
    l1_loss    = nn.L1Loss()
    focal_loss = FocalLoss()
    dice_loss  = DiceLoss()

    total_loss = 0.0
    # metric accumulators
    cls_correct = 0
    cls_total   = 0
    det_ious    = []
    det_accs    = []
    seg_ious    = []

    for batch in tqdm(loader, desc="Training", leave=False):
        rgb      = batch["rgb"].to(device)
        depth    = batch["depth"].to(device)
        masks_gt = batch["masks"].to(device)
        boxes_gt = masks_to_boxes(masks_gt)
        labels   = batch["labels"].to(device)
        has_seg  = batch["has_seg"].to(device)

        x       = torch.cat([rgb, depth], dim=1)
        outputs = model(x)

        # ── losses ──
        pred_boxes = cxcywh_to_xyxy(outputs["boxes"])
        loss_det   = l1_loss(pred_boxes, boxes_gt)

        if has_seg.any():
            loss_bce  = depth_weighted_bce_loss(
                outputs["masks"][has_seg], masks_gt[has_seg], depth[has_seg])
            loss_dice = dice_loss(outputs["masks"][has_seg], masks_gt[has_seg])
            loss_seg  = loss_bce + loss_dice
        else:
            loss_seg = torch.tensor(0.0, device=device)

        loss_cls = focal_loss(outputs["classes"], labels)
        loss     = lambda_det * loss_det + lambda_seg * loss_seg + lambda_cls * loss_cls

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

        # ── metrics (no grad needed) ──
        with torch.no_grad():
            # classification accuracy
            preds        = outputs["classes"].argmax(dim=1)
            cls_correct += (preds == labels).sum().item()
            cls_total   += labels.size(0)

            # detection
            det_ious.append(compute_det_iou(pred_boxes, boxes_gt))
            det_accs.append(compute_det_acc(pred_boxes, boxes_gt))

            # segmentation (only annotated samples)
            if has_seg.any():
                seg_ious.append(compute_seg_iou(
                    outputs["masks"][has_seg], masks_gt[has_seg]))

    return {
        "loss":      total_loss / len(loader),
        "cls_acc":   cls_correct / cls_total,
        "det_iou":   sum(det_ious) / len(det_ious),
        "det_acc":   sum(det_accs) / len(det_accs),
        "seg_iou":   sum(seg_ious) / len(seg_ious) if seg_ious else 0.0,
    }


# ── Validate ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate_one_epoch(model, loader, device):
    model.eval()
    l1_loss    = nn.L1Loss()
    focal_loss = FocalLoss()
    dice_loss  = DiceLoss()

    total_loss  = 0.0
    cls_correct = 0
    cls_total   = 0
    det_ious    = []
    det_accs    = []
    seg_ious    = []

    for batch in tqdm(loader, desc="Validation", leave=False):
        rgb      = batch["rgb"].to(device)
        depth    = batch["depth"].to(device)
        masks_gt = batch["masks"].to(device)
        boxes_gt = masks_to_boxes(masks_gt)
        labels   = batch["labels"].to(device)
        has_seg  = batch["has_seg"].to(device)

        x       = torch.cat([rgb, depth], dim=1)
        outputs = model(x)

        pred_boxes = cxcywh_to_xyxy(outputs["boxes"])
        loss_det   = l1_loss(pred_boxes, boxes_gt)

        if has_seg.any():
            loss_bce  = depth_weighted_bce_loss(
                outputs["masks"][has_seg], masks_gt[has_seg], depth[has_seg])
            loss_dice = dice_loss(outputs["masks"][has_seg], masks_gt[has_seg])
            loss_seg  = loss_bce + loss_dice
        else:
            loss_seg = torch.tensor(0.0, device=device)

        loss_cls = focal_loss(outputs["classes"], labels)
        loss     = loss_det + loss_seg + loss_cls
        total_loss += loss.item()

        preds        = outputs["classes"].argmax(dim=1)
        cls_correct += (preds == labels).sum().item()
        cls_total   += labels.size(0)

        det_ious.append(compute_det_iou(pred_boxes, boxes_gt))
        det_accs.append(compute_det_acc(pred_boxes, boxes_gt))

        if has_seg.any():
            seg_ious.append(compute_seg_iou(
                outputs["masks"][has_seg], masks_gt[has_seg]))

    return {
        "loss":    total_loss / len(loader),
        "cls_acc": cls_correct / cls_total,
        "det_iou": sum(det_ious) / len(det_ious),
        "det_acc": sum(det_accs) / len(det_accs),
        "seg_iou": sum(seg_ious) / len(seg_ious) if seg_ious else 0.0,
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)
    root_dir = "/cs/student/project_msc/2025/rai/jesusr01/object_detection/CW1/dataset/CW1/dataset/RGB_depth_annotations/"

    train_loader, val_loader = build_annotated_train_val_loaders(root_dir)
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    model     = HandGestureMultiTaskNetV2(num_classes=10).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    num_epochs   = 50
    best_val_loss = float("inf")
    os.makedirs("weights",  exist_ok=True)
    os.makedirs("figures",  exist_ok=True)

    # simple log file so you can check progress from terminal
    log_path = "results/training_log.txt"
    os.makedirs("results", exist_ok=True)

    plotter = RealTimeLossPlot(num_epochs=num_epochs)

    for epoch in range(num_epochs):
        if epoch < 5:
            lam = dict(lambda_det=0.0, lambda_seg=2.0, lambda_cls=1.0)
        else:
            lam = dict(lambda_det=1.0, lambda_seg=2.0, lambda_cls=2.0)

        tr = train_one_epoch(model, train_loader, optimizer, device, **lam)
        vl = validate_one_epoch(model, val_loader, device)
        scheduler.step()

        # ── print ──
        print(f"\nEpoch {epoch+1:02d}/{num_epochs}")
        print(f"  TRAIN  loss={tr['loss']:.4f}  cls_acc={tr['cls_acc']:.3f}  "
              f"det_iou={tr['det_iou']:.3f}  det_acc@0.5={tr['det_acc']:.3f}  "
              f"seg_iou={tr['seg_iou']:.3f}")
        print(f"  VAL    loss={vl['loss']:.4f}  cls_acc={vl['cls_acc']:.3f}  "
              f"det_iou={vl['det_iou']:.3f}  det_acc@0.5={vl['det_acc']:.3f}  "
              f"seg_iou={vl['seg_iou']:.3f}")

        # ── log to file ──
        with open(log_path, "a") as f:
            f.write(f"epoch={epoch+1} "
                    f"tr_loss={tr['loss']:.4f} tr_cls={tr['cls_acc']:.3f} "
                    f"tr_det_iou={tr['det_iou']:.3f} tr_det_acc={tr['det_acc']:.3f} "
                    f"tr_seg_iou={tr['seg_iou']:.3f} | "
                    f"vl_loss={vl['loss']:.4f} vl_cls={vl['cls_acc']:.3f} "
                    f"vl_det_iou={vl['det_iou']:.3f} vl_det_acc={vl['det_acc']:.3f} "
                    f"vl_seg_iou={vl['seg_iou']:.3f}\n")

        plotter.update(epoch, tr['loss'], vl['loss'])

        if vl['loss'] < best_val_loss:
            best_val_loss = vl['loss']
            torch.save(model.state_dict(), "weights/best_model_v2.pth")
            print("  ✔ Saved best model")

    plotter.fig.savefig("figures/loss_curve_v2.png")
    print("Done. Best val loss:", best_val_loss)


if __name__ == "__main__":
    main()
