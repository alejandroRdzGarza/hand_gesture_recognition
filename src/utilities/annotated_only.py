from .gesture_dataset import GestureDepthDataset

GESTURE_NAMES = [
    "G01_call", "G02_dislike", "G03_like", "G04_ok", "G05_one",
    "G06_palm", "G07_peace", "G08_rock", "G09_stop", "G10_three"
]

# dataset/gesture_dataset.py
class GestureDepthAnnotatedDataset(GestureDepthDataset):
    def _build_index(self):
        self.samples = []
        gesture_counts = {g: 0 for g in GESTURE_NAMES}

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

                    if not rgb_dir.exists() or not depth_dir.exists() or not ann_dir.exists():
                        continue

                    ann_paths = sorted(ann_dir.glob("*.png"))
                    for ann_path in ann_paths:
                        frame_id = ann_path.stem
                        rgb_path = rgb_dir / f"{frame_id}.png"
                        depth_path = depth_dir / f"{frame_id}.npy"

                        if not rgb_path.exists() or not depth_path.exists():
                            continue

                        self.samples.append({
                            "rgb": rgb_path,
                            "depth": depth_path,
                            "seg": ann_path,
                            "gesture": gesture_idx
                        })
                        gesture_counts[gesture_dir.name] += 1

        print("\n[ANNOTATED DATASET DEBUG] Loaded frames per gesture:")
        for g, c in gesture_counts.items():
            print(f"{g}: {c} frames")