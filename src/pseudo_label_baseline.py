# pseudo_label.py
"""
Two-stage semi-supervised training:
  Stage 1: Train on annotated data only (already done).
  Stage 2: Generate pseudo-labels for unannotated frames,
           then fine-tune on annotated + pseudo-labelled data.

Only high-confidence predictions are kept as pseudo-labels.
"""

import os
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader

from model import HandGestureMultiTaskNet
from dataset.gesture_dataset import GestureDepthDataset
from dataloader import multitask_collate_fn


# ── confidence thresholds ──────────────────────────────────────────────────────
CLS_CONF_THRESH  = 0.80   # softmax probability for accepted classification
MASK_CONF_THRESH = 0.85   # fraction of pixels that must be "certain" (>0.8 or <0.2)
# ──────────────────────────────────────────────────────────────────────────────


def generate_pseudo_labels(
    model: HandGestureMultiTaskNet,
    unannotated_dir: str,
    output_dir: str,
    device: torch.device,
    batch_size: int = 8,
):
    """
    Run inference on every frame in `unannotated_dir` and save:
      - annotation PNG  (single-channel, 0/255)  for frames above thresholds
      - a text manifest listing accepted frames + their pseudo class labels
    """
    model.eval()
    dataset = GestureDepthDataset(root_dir=unannotated_dir)
    loader  = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=multitask_collate_fn, num_workers=2
    )

    out_root  = Path(output_dir)
    accepted  = 0
    rejected  = 0
    manifest  = []   # list of (rgb_path, depth_path, ann_path, label)

    # We need per-sample paths; rebuild a flat list from the dataset
    sample_paths = dataset.samples   # list of dicts with "rgb", "depth", "gesture"

    idx = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Generating pseudo-labels"):
            rgb   = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            B     = rgb.shape[0]

            x       = torch.cat([rgb, depth], dim=1)
            outputs = model(x)

            cls_probs  = outputs["classes"].softmax(dim=1)          # (B, 10)
            cls_conf, cls_pred = cls_probs.max(dim=1)               # (B,)
            mask_probs = torch.sigmoid(outputs["masks"])             # (B,1,H,W)

            for b in range(B):
                s = sample_paths[idx]
                idx += 1

                # ── Classification confidence gate ─────────────────────────
                if cls_conf[b].item() < CLS_CONF_THRESH:
                    rejected += 1
                    continue

                # ── Mask certainty gate ────────────────────────────────────
                mp = mask_probs[b, 0]                  # (H, W)
                certain = ((mp > 0.80) | (mp < 0.20)).float().mean().item()
                if certain < MASK_CONF_THRESH:
                    rejected += 1
                    continue

                # ── Save pseudo annotation ─────────────────────────────────
                # Mirror the source directory structure under output_dir
                rgb_path   = Path(s["rgb"])
                # e.g. .../student/G01_call/clip1/rgb/frame_0001.png
                # We'll reconstruct relative path from the dataset root
                try:
                    rel = rgb_path.relative_to(unannotated_dir)
                except ValueError:
                    rel = Path(*rgb_path.parts[-5:])   # fallback: last 5 parts

                ann_dir  = out_root / rel.parent.parent / "annotation"
                ann_dir.mkdir(parents=True, exist_ok=True)
                ann_path = ann_dir / f"{rgb_path.stem}.png"

                mask_np = (mp.cpu().numpy() > 0.5).astype(np.uint8) * 255
                Image.fromarray(mask_np, mode="L").save(ann_path)

                manifest.append({
                    "rgb":     str(s["rgb"]),
                    "depth":   str(s["depth"]),
                    "ann":     str(ann_path),
                    "gesture": cls_pred[b].item(),
                })
                accepted += 1

    # Save manifest
    manifest_path = out_root / "pseudo_manifest.pt"
    torch.save(manifest, manifest_path)

    print(f"\n[PSEUDO-LABEL] Accepted: {accepted} | Rejected: {rejected} "
          f"({100*accepted/(accepted+rejected+1e-6):.1f}% kept)")
    print(f"[PSEUDO-LABEL] Manifest saved → {manifest_path}")
    return manifest_path


# ── Dataset that reads the manifest ───────────────────────────────────────────

class PseudoLabelDataset(torch.utils.data.Dataset):
    """
    Reads pseudo-labelled samples from a manifest produced by
    `generate_pseudo_labels`.  API is identical to GestureDepthDataset
    so it can be concatenated with the annotated dataset.
    """
    def __init__(self, manifest_path: str, transform_rgb=None):
        from torchvision import transforms
        self.samples  = torch.load(manifest_path)
        self.transform_rgb = transform_rgb or transforms.ToTensor()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]

        # RGB
        rgb = Image.open(s["rgb"]).convert("RGB")
        rgb = self.transform_rgb(rgb)

        # Depth
        depth = torch.from_numpy(
            np.load(s["depth"]).astype(np.float32)
        ).unsqueeze(0)
        depth = (depth / 65535.0).clamp(0.0, 1.0)

        # Mask (pseudo)
        seg = Image.open(s["ann"])
        seg = torch.from_numpy(np.array(seg) > 0).float().unsqueeze(0)

        # BBox derived from mask
        ys, xs = torch.where(seg[0] > 0)
        if len(xs) > 0:
            H, W = seg.shape[1], seg.shape[2]
            bbox = torch.tensor([
                xs.min().float() / W, ys.min().float() / H,
                xs.max().float() / W, ys.max().float() / H,
            ])
        else:
            bbox = torch.zeros(4)

        return {
            "rgb":          rgb,
            "depth":        depth,
            "segmentation": seg,
            "boxes":        bbox,
            "gesture":      torch.tensor(s["gesture"], dtype=torch.long),
            "has_seg":      True,
        }


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = HandGestureMultiTaskNet(num_classes=10).to(device)
    model.load_state_dict(torch.load("weights/best_model_v1.pth", map_location=device))
    base = "/cs/student/project_msc/2025/rai/jesusr01/object_detection/CW1"
    generate_pseudo_labels(
        model=model,
        unannotated_dir="dataset/CW1/dataset/RGB_depth_annotations/",   # adjust to your path
        output_dir="dataset/pseudo_labels_v1/",
        device=device,
        batch_size=8,
    )


if __name__ == "__main__":
    main()