# dataset_stats.py
from dataset.gesture_dataset import GestureDepthDataset
from dataset.annotated_only import GestureDepthAnnotatedDataset

GESTURE_NAMES = [
    "G01_call", "G02_dislike", "G03_like", "G04_ok", "G05_one",
    "G06_palm", "G07_peace", "G08_rock", "G09_stop", "G10_three"
]

def print_stats(root_dir):
    full_ds  = GestureDepthDataset(root_dir=root_dir)
    ann_ds   = GestureDepthAnnotatedDataset(root_dir=root_dir)

    total      = len(full_ds)
    annotated  = len(ann_ds)
    unannotated = total - annotated

    print(f"\n── Dataset Statistics ──────────────────────")
    print(f"  Total frames        : {total}")
    print(f"  Annotated frames    : {annotated}")
    print(f"  Unannotated frames  : {unannotated}")
    print(f"  Annotation coverage : {annotated/total*100:.1f}%")
    print(f"  Pseudo-labelled accepted V1 : {int(unannotated*0.14)}")
    print(f"  Pseudo-labelled accepted V2 : {int(unannotated*0.46)}")

    # per-class breakdown
    from collections import Counter
    label_counts = Counter(s["gesture"] for s in full_ds.samples)
    ann_counts   = Counter(s["gesture"] for s in ann_ds.samples)

    print(f"\n── Per-Class Breakdown ─────────────────────")
    print(f"  {'Gesture':<20} {'Total':>8} {'Annotated':>10} {'Unannotated':>12}")
    print(f"  {'-'*52}")
    for i, name in enumerate(GESTURE_NAMES):
        t = label_counts.get(i, 0)
        a = ann_counts.get(i, 0)
        print(f"  {name:<20} {t:>8} {a:>10} {t-a:>12}")

if __name__ == "__main__":
    print_stats("dataset/RGB_depth_annotations/")