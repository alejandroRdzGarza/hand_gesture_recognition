# data loading + preprocessing
#dataloader.py
# dataloader.py
import torch
from torch.utils.data import DataLoader
from dataset.gesture_dataset import GestureDepthDataset
from torch.utils.data import random_split
from dataset.annotated_only import GestureDepthAnnotatedDataset
from dataset.test_dataset import GestureDepthTestDataset


def multitask_collate_fn(batch):
    if torch.rand(1).item() < 0.001:  # random occasional print
        print("\n[COLLATE DEBUG]")
        print("Batch RGB:", batch[0]["rgb"].shape)
        print("Batch boxes:", batch[0]["boxes"])
        print("Batch has_seg:", batch[0]["has_seg"])
        
    return {
        "rgb": torch.stack([b["rgb"] for b in batch]),
        "depth": torch.stack([b["depth"] for b in batch]),
        "masks": torch.stack([b["segmentation"] for b in batch]),
        "boxes": torch.stack([b["boxes"] for b in batch]),
        "labels": torch.stack([b["gesture"] for b in batch]),
        "has_seg": torch.tensor(
            [b["has_seg"] for b in batch], dtype=torch.bool
        ),
    }


def build_dataloader(
    root_dir,
    batch_size=8,
    shuffle=True,
    num_workers=1
):
    dataset = GestureDepthDataset(root_dir=root_dir)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=multitask_collate_fn
    )

    return loader

def build_train_val_loaders(root_dir, batch_size=8, val_ratio=0.2):

    full_dataset = GestureDepthDataset(root_dir=root_dir)
    val_size = int(len(full_dataset) * val_ratio)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=multitask_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=multitask_collate_fn)

    return train_loader, val_loader

def build_annotated_loader(root_dir, batch_size=8, shuffle=True, num_workers=1):
    dataset = GestureDepthAnnotatedDataset(root_dir=root_dir)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=multitask_collate_fn
    )
    return loader

def build_annotated_train_val_loaders(root_dir, batch_size=8, val_ratio=0.2):
    full_dataset = GestureDepthAnnotatedDataset(root_dir=root_dir)
    val_size = int(len(full_dataset) * val_ratio)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=multitask_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=multitask_collate_fn)

    return train_loader, val_loader

def build_test_loader(root_dir, batch_size=8):
    test_dataset = GestureDepthTestDataset(root_dir=root_dir)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, collate_fn=multitask_collate_fn)
    return test_loader
