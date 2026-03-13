# dataset/gesture_dataset.pyimport numpy as np
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np


GESTURE_NAMES = [
    "G01_call", "G02_dislike", "G03_like", "G04_ok", "G05_one",
    "G06_palm", "G07_peace", "G08_rock", "G09_stop", "G10_three"
]


class GestureDepthDataset(Dataset):
    def __init__(self, root_dir, transform_rgb=None):
        """
        root_dir: path to RGB_depth_annotations/
        """
        self.root_dir = Path(root_dir)
        self.transform_rgb = transform_rgb or transforms.ToTensor()

        self.samples = []
        self.gesture_to_idx = {g: i for i, g in enumerate(GESTURE_NAMES)}

        self._build_index()

    def _build_index(self):
        for student_dir in sorted(self.root_dir.iterdir()):
            if not student_dir.is_dir():
                continue

            for gesture_dir in student_dir.iterdir():
                if gesture_dir.name not in self.gesture_to_idx:
                    continue

                gesture_idx = self.gesture_to_idx[gesture_dir.name]

                for clip_dir in gesture_dir.glob("clip*"):
                    rgb_dir = clip_dir / "rgb"
                    depth_dir = clip_dir / "depth_raw"
                    ann_dir = clip_dir / "annotation"

                    if not rgb_dir.exists() or not depth_dir.exists():
                        continue

                    for rgb_path in sorted(rgb_dir.glob("frame_*.png")):
                        frame_id = rgb_path.stem
                        depth_path = depth_dir / f"{frame_id}.npy"
                        ann_path = ann_dir / f"{frame_id}.png"

                        if not depth_path.exists():
                            continue

                        self.samples.append({
                            "rgb": rgb_path,
                            "depth": depth_path,
                            "seg": ann_path if ann_path.exists() else None,
                            "gesture": gesture_idx
                        })

    def __len__(self):
        return len(self.samples)

    def _mask_to_bbox(self, mask):
        ys, xs = torch.where(mask > 0)
        if len(xs) == 0:
            return torch.zeros(4)

        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()

        h, w = mask.shape
        return torch.tensor([
            x1 / w, y1 / h, x2 / w, y2 / h
        ], dtype=torch.float32)


    def __getitem__(self, idx):
        s = self.samples[idx]

        # RGB
        rgb = Image.open(s["rgb"]).convert("RGB")
        rgb = self.transform_rgb(rgb)

        # Depth
        depth = torch.from_numpy(
            np.load(s["depth"]).astype(np.float32)
        ).unsqueeze(0)

        # --- ADD THIS NORMALIZATION ---
        depth = depth / 65535.0       # scale uint16-like depth to [0,1]
        depth = torch.clamp(depth, 0.0, 1.0)
        # --------------------------------

        # Segmentation + bbox
        if s["seg"] is not None:
            seg = Image.open(s["seg"])
            seg = torch.from_numpy(np.array(seg) > 0).float().unsqueeze(0)
            bbox = self._mask_to_bbox(seg[0])
            has_seg = True
        else:
            seg = torch.zeros((1, rgb.shape[1], rgb.shape[2]))
            bbox = torch.zeros(4)
            has_seg = False

        if idx < 5:  # only print first few samples
            print("\n[DATASET DEBUG]")
            print("RGB shape:", rgb.shape)
            print("Depth shape:", depth.shape)
            print("Depth min/max:", depth.min().item(), depth.max().item())
            print("Seg unique values:", torch.unique(seg))
            print("BBox (x1,y1,x2,y2):", bbox)
            print("Gesture label:", s["gesture"])

        if bbox.sum() > 0:
            assert bbox[2] >= bbox[0], "Invalid bbox: x2 < x1"
            assert bbox[3] >= bbox[1], "Invalid bbox: y2 < y1"

        return {
            "rgb": rgb,
            "depth": depth,
            "segmentation": seg,
            "boxes": bbox,
            "gesture": torch.tensor(s["gesture"], dtype=torch.long),
            "has_seg": has_seg
        }