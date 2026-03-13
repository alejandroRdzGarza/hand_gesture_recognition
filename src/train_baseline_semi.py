# train_semi_v1.py
"""
Stage-2 semi-supervised fine-tuning.

Combines:
  - All annotated frames  (ground-truth masks, hard labels)
  - Pseudo-labelled frames (model-generated masks, soft/hard labels)

Key design choices:
  - Lower learning rate than Stage 1 (avoid catastrophic forgetting)
  - Pseudo samples get a lower loss weight (they're noisier)
  - Aggressive augmentation to fight the train→test domain gap
  - Cosine LR schedule with warm restarts
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, random_split
from tqdm import tqdm

from model import HandGestureMultiTaskNet
from dataset.annotated_only import GestureDepthAnnotatedDataset
from pseudo_label import PseudoLabelDataset
from dataloader import multitask_collate_fn
from train import DiceLoss, depth_weighted_bce_loss
from utils import FocalLoss, cxcywh_to_xyxy, masks_to_boxes
from visualise import RealTimeLossPlot


# ── Augmentation (torchvision v2 or albumentations-free) ──────────────────────
import torchvision.transforms.v2 as T
import torchvision.transforms.functional as TF
import random


class PairedAugment:
    """
    Applies identical spatial transforms to RGB, depth, and mask.
    Called inside a custom collate — but here we apply it sample-wise
    in __getitem__ by wrapping the dataset.
    """
    def __init__(self, p_flip=0.5, p_color=0.8, p_crop=0.5):
        self.p_flip  = p_flip
        self.p_color = p_color
        self.p_crop  = p_crop
        self.color_jitter = T.ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1
        )

    def __call__(self, rgb, depth, seg):
        # Random horizontal flip
        if random.random() < self.p_flip:
            rgb   = TF.hflip(rgb)
            depth = TF.hflip(depth)
            seg   = TF.hflip(seg)

        # Random rotation ±15°
        angle = random.uniform(-15, 15)
        rgb   = TF.rotate(rgb,   angle)
        depth = TF.rotate(depth, angle)
        seg   = TF.rotate(seg,   angle)

        # Color jitter on RGB only
        if random.random() < self.p_color:
            rgb = self.color_jitter(rgb)

        # Random crop (80–100 % of original, then resize back)
        if random.random() < self.p_crop:
            _, H, W = rgb.shape
            scale = random.uniform(0.80, 1.0)
            ch, cw = int(H * scale), int(W * scale)
            top  = random.randint(0, H - ch)
            left = random.randint(0, W - cw)
            rgb   = TF.resized_crop(rgb,   top, left, ch, cw, (H, W),
                                    interpolation=TF.InterpolationMode.BILINEAR)
            depth = TF.resized_crop(depth, top, left, ch, cw, (H, W),
                                    interpolation=TF.InterpolationMode.NEAREST)
            seg   = TF.resized_crop(seg,   top, left, ch, cw, (H, W),
                                    interpolation=TF.InterpolationMode.NEAREST)

        return rgb, depth, seg


class TaggedDataset(torch.utils.data.Dataset):
    """Wraps a dataset and tags each sample as pseudo or real."""
    def __init__(self, ds, is_pseudo):
        self.ds = ds
        self.tag = is_pseudo
    def __len__(self): return len(self.ds)
    def __getitem__(self, i):
        s = self.ds[i]
        s["is_pseudo"] = self.tag
        return s


class AugmentedWrapper(torch.utils.data.Dataset):
    """Wraps any dataset and applies PairedAugment during training."""
    def __init__(self, dataset, augment: PairedAugment = None):
        self.dataset  = dataset
        self.augment  = augment

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        if self.augment is not None:
            rgb, depth, seg = self.augment(
                sample["rgb"], sample["depth"], sample["segmentation"]
            )
            sample = {**sample, "rgb": rgb, "depth": depth, "segmentation": seg}
            # Recompute bbox from augmented mask
            ys, xs = torch.where(sample["segmentation"][0] > 0)
            if len(xs) > 0:
                H, W = sample["segmentation"].shape[1:]
                sample["boxes"] = torch.tensor([
                    xs.min().float()/W, ys.min().float()/H,
                    xs.max().float()/W, ys.max().float()/H,
                ])
            else:
                sample["boxes"] = torch.zeros(4)
        return sample


# ── Loss ───────────────────────────────────────────────────────────────────────

def compute_loss(outputs, batch, device, dice_loss, focal_loss,
                 l1_loss, lambda_det, lambda_seg, lambda_cls,
                 pseudo_weight=1.0):

    rgb      = batch["rgb"].to(device)
    depth    = batch["depth"].to(device)
    masks_gt = batch["masks"].to(device)
    boxes_gt = masks_to_boxes(masks_gt)
    labels   = batch["labels"].to(device)
    has_seg  = batch["has_seg"].to(device)
    is_pseudo = batch.get("is_pseudo",
                          torch.zeros(rgb.shape[0], dtype=torch.bool)).to(device)

    pred_boxes = cxcywh_to_xyxy(outputs["boxes"])
    loss_det   = l1_loss(pred_boxes, boxes_gt)

    if has_seg.any():
        loss_bce  = depth_weighted_bce_loss(
            outputs["masks"][has_seg], masks_gt[has_seg], depth[has_seg]
        )
        loss_dice = dice_loss(outputs["masks"][has_seg], masks_gt[has_seg])
        loss_seg  = loss_bce + loss_dice
    else:
        loss_seg = torch.tensor(0.0, device=device)

    loss_cls = focal_loss(outputs["classes"], labels)

    # Down-weight pseudo samples slightly
    w = torch.where(is_pseudo, torch.tensor(pseudo_weight, device=device),
                    torch.tensor(1.0, device=device)).mean()

    return w * (lambda_det * loss_det + lambda_seg * loss_seg + lambda_cls * loss_cls)


# ── Train / validate loops ─────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device,
                    lambda_det, lambda_seg, lambda_cls,
                    pseudo_weight=0.6):
    model.train()
    l1_loss    = nn.L1Loss()
    dice_loss  = DiceLoss()
    focal_loss = FocalLoss()
    total = 0.0

    for i, batch in enumerate(tqdm(loader, desc="Train", leave=False)):
        rgb   = batch["rgb"].to(device)
        depth = batch["depth"].to(device)
        x     = torch.cat([rgb, depth], dim=1)
        out   = model(x)
        loss  = compute_loss(out, batch, device, dice_loss, focal_loss,
                             l1_loss, lambda_det, lambda_seg, lambda_cls,
                             pseudo_weight)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()

    return total / len(loader)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    l1_loss    = nn.L1Loss()
    dice_loss  = DiceLoss()
    focal_loss = FocalLoss()
    total = 0.0

    for batch in tqdm(loader, desc="Val", leave=False):
        rgb   = batch["rgb"].to(device)
        depth = batch["depth"].to(device)
        x     = torch.cat([rgb, depth], dim=1)
        out   = model(x)
        loss  = compute_loss(out, batch, device, dice_loss, focal_loss,
                             l1_loss, 1.0, 2.0, 2.0)
        total += loss.item()

    return total / len(loader)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    # ── Datasets ──────────────────────────────────────────────────────────────
    augment   = PairedAugment()
    base = "/cs/student/project_msc/2025/rai/jesusr01/object_detection/CW1"
    ann_full  = GestureDepthAnnotatedDataset(f"{base}/dataset/CW1/dataset/RGB_depth_annotations/")
    pseudo_ds = PseudoLabelDataset("dataset/pseudo_labels_v1/pseudo_manifest.pt")

    # Mark pseudo samples so we can down-weight them
    class TaggedDataset(torch.utils.data.Dataset):
        def __init__(self, ds, is_pseudo):
            self.ds = ds
            self.tag = is_pseudo
        def __len__(self): return len(self.ds)
        def __getitem__(self, i):
            s = self.ds[i]
            s["is_pseudo"] = self.tag
            return s

    ann_train_aug  = AugmentedWrapper(TaggedDataset(ann_full, False),  augment)
    pseudo_aug     = AugmentedWrapper(TaggedDataset(pseudo_ds, True),  augment)
    combined_train = ConcatDataset([ann_train_aug, pseudo_aug])

    # Use 15 % of annotated data as validation (no augmentation, no pseudo)
    val_size   = int(0.15 * len(ann_full))
    train_ann_size = len(ann_full) - val_size
    _, val_ann = random_split(ann_full, [train_ann_size, val_size])

    train_loader = DataLoader(combined_train, batch_size=8, shuffle=True,
                              collate_fn=multitask_collate_fn, num_workers=0)
    val_loader   = DataLoader(val_ann, batch_size=8, shuffle=False,
                              collate_fn=multitask_collate_fn, num_workers=0)

    print(f"Train samples: {len(combined_train)}  |  Val samples: {len(val_ann)}")

    # ── Model — load Stage-1 weights ──────────────────────────────────────────
    model = HandGestureMultiTaskNet(num_classes=10).to(device)
    model.load_state_dict(torch.load("weights/best_model_v1.pth", map_location=device))

    # Lower LR to avoid forgetting Stage-1 knowledge
    optimizer = optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    num_epochs  = 40
    best_val    = float("inf")
    os.makedirs("weights", exist_ok=True)
    plotter = RealTimeLossPlot(num_epochs=num_epochs)

    for epoch in range(num_epochs):
        # Warm-up: freeze detection head for first 3 epochs
        # so the pseudo-label noise doesn't disturb it early
        if epoch < 3:
            lam = dict(lambda_det=0.0, lambda_seg=2.0, lambda_cls=2.0)
        else:
            lam = dict(lambda_det=1.0, lambda_seg=2.0, lambda_cls=2.0)

        train_loss = train_one_epoch(model, train_loader, optimizer, device,
                                     pseudo_weight=0.6, **lam)
        val_loss   = validate(model, val_loader, device)
        scheduler.step()

        print(f"Epoch {epoch+1}/{num_epochs}  "
              f"train={train_loss:.4f}  val={val_loss:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")
        plotter.update(epoch, train_loss, val_loss)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "weights/best_model_semi_v1.pth")
            print("  ✔ Saved best_model_semi.pth")

    plotter.fig.savefig("figures/loss_curve_semi.png")
    print("Done. Best val loss:", best_val)


if __name__ == "__main__":
    main()
