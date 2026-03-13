"""
Stage-2 semi-supervised fine-tuning.

Combines:
  - All annotated frames  (ground-truth masks, hard labels)
  - Pseudo-labelled frames (model-generated masks, soft/hard labels)
"""
#train_semi_v2.py
import os
import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, random_split
from tqdm import tqdm
import torchvision.transforms.functional as TF
import random

from model_v2 import HandGestureMultiTaskNetV2
from dataset.annotated_only import GestureDepthAnnotatedDataset
from pseudo_label import PseudoLabelDataset
from dataloader import multitask_collate_fn
from utils import FocalLoss, cxcywh_to_xyxy, masks_to_boxes
from visualise import RealTimeLossPlot

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = "/cs/student/project_msc/2025/rai/jesusr01/object_detection/CW1/"


# ── Losses ─────────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets):
        probs   = torch.sigmoid(logits).view(logits.size(0), -1)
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


# ── Augmentation ───────────────────────────────────────────────────────────────

class PairedAugment:
    def __init__(self, p_flip=0.5, p_color=0.8, p_crop=0.5):
        self.p_flip  = p_flip
        self.p_color = p_color
        self.p_crop  = p_crop
        from torchvision.transforms import ColorJitter
        self.color_jitter = ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1
        )

    def __call__(self, rgb, depth, seg):
        if random.random() < self.p_flip:
            rgb, depth, seg = TF.hflip(rgb), TF.hflip(depth), TF.hflip(seg)

        angle = random.uniform(-15, 15)
        rgb   = TF.rotate(rgb,   angle)
        depth = TF.rotate(depth, angle)
        seg   = TF.rotate(seg,   angle)

        if random.random() < self.p_color:
            rgb = self.color_jitter(rgb)

        if random.random() < self.p_crop:
            _, H, W = rgb.shape
            scale   = random.uniform(0.80, 1.0)
            ch, cw  = int(H * scale), int(W * scale)
            top     = random.randint(0, H - ch)
            left    = random.randint(0, W - cw)
            rgb   = TF.resized_crop(rgb,   top, left, ch, cw, (H, W),
                                    interpolation=TF.InterpolationMode.BILINEAR)
            depth = TF.resized_crop(depth, top, left, ch, cw, (H, W),
                                    interpolation=TF.InterpolationMode.NEAREST)
            seg   = TF.resized_crop(seg,   top, left, ch, cw, (H, W),
                                    interpolation=TF.InterpolationMode.NEAREST)

        return rgb, depth, seg


class TaggedDataset(torch.utils.data.Dataset):
    """Tags each sample as pseudo or real so loss can weight them differently."""
    def __init__(self, ds, is_pseudo):
        self.ds  = ds
        self.tag = is_pseudo

    def __len__(self): return len(self.ds)

    def __getitem__(self, i):
        s = self.ds[i]
        s["is_pseudo"] = self.tag
        return s


class AugmentedWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset, augment=None):
        self.dataset = dataset
        self.augment = augment

    def __len__(self): return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        if self.augment is not None:
            rgb, depth, seg = self.augment(
                sample["rgb"], sample["depth"], sample["segmentation"]
            )
            sample = {**sample, "rgb": rgb, "depth": depth, "segmentation": seg}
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


# ── Loss computation ───────────────────────────────────────────────────────────

def compute_loss(outputs, batch, device, dice_loss, focal_loss, l1_loss,
                 lambda_det, lambda_seg, lambda_cls, pseudo_weight=1.0):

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
            outputs["masks"][has_seg], masks_gt[has_seg], depth[has_seg])
        loss_dice = dice_loss(outputs["masks"][has_seg], masks_gt[has_seg])
        loss_seg  = loss_bce + loss_dice
    else:
        loss_seg = torch.tensor(0.0, device=device)

    loss_cls = focal_loss(outputs["classes"], labels)

    w = torch.where(is_pseudo,
                    torch.tensor(pseudo_weight, device=device),
                    torch.tensor(1.0, device=device)).mean()

    return w * (lambda_det * loss_det + lambda_seg * loss_seg + lambda_cls * loss_cls)


# ── Train / validate ───────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device,
                    lambda_det, lambda_seg, lambda_cls, pseudo_weight=0.6):
    model.train()
    l1_loss    = nn.L1Loss()
    dice_loss  = DiceLoss()
    focal_loss = FocalLoss()
    total      = 0.0

    for batch in tqdm(loader, desc="Train", leave=False):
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
    total      = 0.0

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
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.cuda.empty_cache()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    # ── Datasets ──────────────────────────────────────────────────────────────
    augment   = PairedAugment()
    ann_full  = GestureDepthAnnotatedDataset(
        f"{BASE}/dataset/CW1/dataset/RGB_depth_annotations/"
    )
    pseudo_ds = PseudoLabelDataset(
        f"{BASE}/dataset/pseudo_labels/pseudo_manifest.pt"
    )

    ann_train_aug  = AugmentedWrapper(TaggedDataset(ann_full,  False), augment)
    pseudo_aug     = AugmentedWrapper(TaggedDataset(pseudo_ds, True),  augment)
    combined_train = ConcatDataset([ann_train_aug, pseudo_aug])

    val_size       = int(0.15 * len(ann_full))
    train_ann_size = len(ann_full) - val_size
    _, val_ann     = random_split(ann_full, [train_ann_size, val_size])

    train_loader = DataLoader(combined_train, batch_size=8, shuffle=True,
                              collate_fn=multitask_collate_fn, num_workers=4)
    val_loader   = DataLoader(val_ann, batch_size=8, shuffle=False,
                              collate_fn=multitask_collate_fn, num_workers=4)

    print(f"Train samples: {len(combined_train)}  |  Val samples: {len(val_ann)}")

    # ── Model — load V2 Stage-1 weights ───────────────────────────────────────
    model = HandGestureMultiTaskNetV2(num_classes=10).to(device)
    model.load_state_dict(
        torch.load(f"{BASE}/weights/best_model_v2.pth", map_location=device)
    )

    optimizer = optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )

    num_epochs = 40
    best_val   = float("inf")
    os.makedirs(f"{BASE}/weights",  exist_ok=True)
    os.makedirs(f"{BASE}/figures",  exist_ok=True)
    os.makedirs(f"{BASE}/results",  exist_ok=True)

    log_path = f"{BASE}/results/training_log_semi.txt"
    plotter  = RealTimeLossPlot(num_epochs=num_epochs)

    for epoch in range(num_epochs):
        if epoch < 3:
            lam = dict(lambda_det=0.0, lambda_seg=2.0, lambda_cls=2.0)
        else:
            lam = dict(lambda_det=1.0, lambda_seg=2.0, lambda_cls=2.0)

        train_loss = train_one_epoch(model, train_loader, optimizer, device,
                                     pseudo_weight=0.6, **lam)
        val_loss   = validate(model, val_loader, device)
        scheduler.step()

        print(f"Epoch {epoch+1:02d}/{num_epochs}  "
              f"train={train_loss:.4f}  val={val_loss:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        with open(log_path, "a") as f:
            f.write(f"epoch={epoch+1} train={train_loss:.4f} val={val_loss:.4f}\n")

        plotter.update(epoch, train_loss, val_loss)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(),
                       f"{BASE}/weights/best_model_semi.pth")
            print("  ✔ Saved best_model_semi.pth")

    plotter.fig.savefig(f"{BASE}/figures/loss_curve_semi.png")
    print(f"Done. Best val loss: {best_val:.4f}")


if __name__ == "__main__":
    main()
