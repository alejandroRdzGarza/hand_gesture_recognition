# training loop(s)
#train_v1.py

import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from model import HandGestureMultiTaskNet
from dataloader import build_train_val_loaders, build_annotated_train_val_loaders
from visualise import RealTimeLossPlot
from utils import cxcywh_to_xyxy, bbox_iou, masks_to_boxes, FocalLoss
from torch.amp.grad_scaler import GradScaler



# 1. Utility: Dice Loss (Segmentation)
class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        union = probs.sum(dim=1) + targets.sum(dim=1)

        dice = (2. * intersection + self.eps) / (union + self.eps)
        return 1 - dice.mean()
    
# 2. Utility: Depth Gradient (for Depth-Weighted Loss)
def compute_depth_gradient(depth):
    """
    depth: (B, 1, H, W)
    returns: normalized gradient magnitude (B, 1, H, W)
    """
    gx = depth[:, :, :, 1:] - depth[:, :, :, :-1]
    gy = depth[:, :, 1:, :] - depth[:, :, :-1, :]

    gx = torch.nn.functional.pad(gx, (0, 1, 0, 0))
    gy = torch.nn.functional.pad(gy, (0, 0, 0, 1))

    grad = torch.sqrt(gx ** 2 + gy ** 2)
    grad = grad / (grad.max() + 1e-6)

    return grad

# 3. Depth-Weighted BCE Loss
def depth_weighted_bce_loss(mask_logits, mask_gt, depth, alpha=2.0):
    """
    mask_logits: (B, 1, H, W)
    mask_gt: (B, 1, H, W) with {0,1}
    depth: (B, 1, H, W)
    """
    bce = nn.functional.binary_cross_entropy_with_logits(
        mask_logits, mask_gt, reduction="none"
    )

    depth_grad = compute_depth_gradient(depth)
    weight = 1.0 + alpha * depth_grad

    loss = (weight * bce).mean()
    return loss

#training function
def train_one_epoch(model, loader, optimizer, device,
                    lambda_det=1.0, lambda_seg=1.0, lambda_cls=1.0):
    model.train()

    l1_loss = nn.L1Loss()
    focal_loss = FocalLoss()
    dice_loss = DiceLoss()

    total_loss = 0.0

    for batch in tqdm(loader, desc="Training", leave=False):
        rgb = batch["rgb"].to(device)
        depth = batch["depth"].to(device)
        masks_gt = batch["masks"].to(device)
        boxes_gt = masks_to_boxes(masks_gt)
        labels = batch["labels"].to(device)
        has_seg = batch["has_seg"].to(device)

        x = torch.cat([rgb, depth], dim=1)
        outputs = model(x)

        # Detection loss
        # Detection loss
        pred_boxes = cxcywh_to_xyxy(outputs["boxes"])
        loss_det = l1_loss(pred_boxes, boxes_gt)
            
        if has_seg.any():
            loss_bce = depth_weighted_bce_loss(
                outputs["masks"][has_seg],
                masks_gt[has_seg],
                depth[has_seg]
            )
            loss_dice = dice_loss(
                outputs["masks"][has_seg],
                masks_gt[has_seg]
            )
            loss_seg = loss_bce + loss_dice
        else:
            loss_seg = torch.tensor(0.0, device=device)

        # Classification loss
        loss_cls = focal_loss(outputs["classes"], labels)

        # Total loss
        loss = (
            lambda_det * loss_det
            + lambda_seg * loss_seg
            + lambda_cls * loss_cls
        )
        
        if torch.rand(1).item() < 0.001:
            print("\n[TRAIN DEBUG]")
            print("Loss det:", loss_det.item())
            print("Loss seg:", loss_seg.item() if has_seg.any() else "N/A")
            print("Loss cls:", loss_cls.item())
            print("Boxes GT[0]:", boxes_gt[0])
            print("Boxes Pred[0]:", outputs["boxes"][0])
            print("Mask pred mean:", torch.sigmoid(outputs["masks"]).mean().item())
            print("Class logits[0]:", outputs["classes"][0].softmax(dim=0))
            
            print("[DEBUG]")
            print("boxes pred:", pred_boxes[0].detach().cpu())
            print("boxes gt:  ", boxes_gt[0].cpu())
            print("IoU:", bbox_iou(pred_boxes[:1], boxes_gt[:1]).item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

#validation function
@torch.no_grad()
def validate_one_epoch(model, loader, device):
    model.eval()

    total_loss = 0.0
    l1_loss = nn.L1Loss()
    focal_loss = FocalLoss()
    dice_loss = DiceLoss()

    for batch in tqdm(loader, desc="Validation", leave=False):
        rgb = batch["rgb"].to(device)
        masks_gt = batch["masks"].to(device)
        boxes_gt = masks_to_boxes(masks_gt)
        depth = batch["depth"].to(device)
        labels = batch["labels"].to(device)

        x = torch.cat([rgb, depth], dim=1)
        outputs = model(x)

        # Detection loss
        pred_boxes = cxcywh_to_xyxy(outputs["boxes"])
        loss_det = l1_loss(pred_boxes, boxes_gt)
        
        has_seg = batch["has_seg"].to(device)
        if has_seg.any():
            loss_bce = depth_weighted_bce_loss(
                outputs["masks"][has_seg],
                masks_gt[has_seg],
                depth[has_seg]
            )
            loss_dice = dice_loss(
                outputs["masks"][has_seg],
                masks_gt[has_seg]
            )
            loss_seg = loss_bce + loss_dice
        else:
            loss_seg = torch.tensor(0.0, device=device)
        loss_cls = focal_loss(outputs["classes"], labels)

        loss = loss_det + loss_seg + loss_cls
        total_loss += loss.item()

    return total_loss / len(loader)

def main():
    # 1. Device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("MPS available:", torch.backends.mps.is_available())
    print("MPS currently enabled:", torch.backends.mps.is_built())
    print("Using device:", device)

    root_dir = "dataset/RGB_depth_annotations/"

    #train_loader, val_loader = build_train_val_loaders(root_dir)
    train_loader, val_loader = build_annotated_train_val_loaders(root_dir)
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    model = HandGestureMultiTaskNet(num_classes=10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 50
    os.makedirs("weights", exist_ok=True)

    best_val_loss = float("inf")
    plotter = RealTimeLossPlot(num_epochs=num_epochs)
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        if epoch < 5:
            lambda_det = 0.0
            lambda_cls = 1.0
            lambda_seg = 2.0
        else:
            lambda_det=1.0
            lambda_seg=2.0
            lambda_cls=2.0

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            lambda_det=lambda_det,
            lambda_seg=lambda_seg,
            lambda_cls=lambda_cls
        )
        val_loss = validate_one_epoch(
            model, val_loader, device
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")
        plotter.update(epoch, train_loss, val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                model.state_dict(),
                "weights/best_model.pth"
            )
            print("✔ Saved best model")
    plot_filename="figures/loss_curve.png"
    plotter.fig.savefig(plot_filename)
    print(f"✔ Saved loss plot to {plot_filename}")
if __name__ == "__main__":
    main()