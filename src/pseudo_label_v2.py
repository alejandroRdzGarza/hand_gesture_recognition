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

from model_v2 import HandGestureMultiTaskNetV2
from dataset.gesture_dataset import GestureDepthDataset
from dataloader import multitask_collate_fn

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = "/cs/student/project_msc/2025/rai/jesusr01/object_detection/CW1"

# ── Confidence thresholds ──────────────────────────────────────────────────────
CLS_CONF_THRESH  = 0.80   # softmax probability for accepted classification
MASK_CONF_THRESH = 0.85   # fraction of pixels that must be "certain" (>0.8 or <0.2)
# ──────────────────────────────────────────────────────────────────────────────


def generate_pseudo_labels(
    model: HandGestureMultiTaskNetV2,
    unannotated_dir: str,
    output_dir: str,
    device: torch.device,
    batch_size: int = 8,
):
    model.eval()
    dataset = GestureDepthDataset(root_dir=unannotated_dir)
    loader  = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=multitask_collate_fn, num_workers=4
    )

    out_root     = Path(output_dir)
    accepted     = 0
    rejected_cls = 0
    rejected_msk = 0
    manifest     = []

    sample_paths = dataset.samples

    idx = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Generating pseudo-labels"):
            rgb   = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            B     = rgb.shape[0]

            x       = torch.cat([rgb, depth], dim=1)
            outputs = model(x)

            cls_probs          = outputs["classes"].softmax(dim=1)
            cls_conf, cls_pred = cls_probs.max(dim=1)
            mask_probs         = torch.sigmoid(outputs["masks"])

            for b in range(B):
                s = sample_paths[idx]
                idx += 1

                # ── Classification confidence gate ─────────────────────────
                if cls_conf[b].item() < CLS_CONF_THRESH:
                    rejected_cls += 1
                    continue

                # ── Mask certainty gate ────────────────────────────────────
                mp      = mask_probs[b, 0]
                certain = ((mp > 0.80) | (mp < 0.20)).float().mean().item()
                if certain < MASK_CONF_THRESH:
                    rejected_msk += 1
                    continue

                # ── Save pseudo annotation ─────────────────────────────────
                rgb_path = Path(s["rgb"])
                try:
                    rel = rgb_path.relative_to(unannotated_dir)
                except ValueError:
                    rel = Path(*rgb_path.parts[-5:])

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

    total = accepted + rejected_cls + rejected_msk
    manifest_path = out_root / "pseudo_manifest.pt"
    torch.save(manifest, manifest_path)

    print(f"\n[PSEUDO-LABEL] Accepted     : {accepted} ({100*accepted/total:.1f}%)")
    print(f"[PSEUDO-LABEL] Rejected cls : {rejected_cls} ({100*rejected_cls/total:.1f}%)")
    print(f"[PSEUDO-LABEL] Rejected mask: {rejected_msk} ({100*rejected_msk/total:.1f}%)")
    print(f"[PSEUDO-LABEL] Manifest saved → {manifest_path}")
    return manifest_path


class PseudoLabelDataset(torch.utils.data.Dataset):
    def __init__(self, manifest_path: str, transform_rgb=None):
        from torchvision import transforms
        self.samples       = torch.load(manifest_path)
        self.transform_rgb = transform_rgb or transforms.ToTensor()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]

        rgb = Image.open(s["rgb"]).convert("RGB")
        rgb = self.transform_rgb(rgb)

        depth = torch.from_numpy(
            np.load(s["depth"]).astype(np.float32)
        ).unsqueeze(0)
        depth = (depth / 65535.0).clamp(0.0, 1.0)

        seg = Image.open(s["ann"])
        seg = torch.from_numpy(np.array(seg) > 0).float().unsqueeze(0)

        ys, xs = torch.where(seg[0] > 0)
        if len(xs) > 0:
            H, W  = seg.shape[1], seg.shape[2]
            bbox  = torch.tensor([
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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    model = HandGestureMultiTaskNetV2(num_classes=10).to(device)
    model.load_state_dict(
        torch.load(f"{BASE}/weights/best_model_v2.pth", map_location=device)
    )

    generate_pseudo_labels(
        model=model,
        unannotated_dir=f"{BASE}/dataset/CW1/dataset/RGB_depth_annotations/",
        output_dir=f"{BASE}/dataset/pseudo_labels/",
        device=device,
        batch_size=16,   # larger batch = faster on GPU
    )


if __name__ == "__main__":
    main()
