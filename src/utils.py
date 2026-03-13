# helper functions (metrics, visualisation helpers, etc.)

# utils.py
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix

# ----------------------
# Detection Metrics
# ----------------------
def bbox_iou(box1, box2):
    """
    box1, box2: (B,4) [x1,y1,x2,y2]
    Returns IoU for each pair
    """
    xA = torch.max(box1[:,0], box2[:,0])
    yA = torch.max(box1[:,1], box2[:,1])
    xB = torch.min(box1[:,2], box2[:,2])
    yB = torch.min(box1[:,3], box2[:,3])
    
    interArea = (xB - xA).clamp(0) * (yB - yA).clamp(0)
    box1Area = (box1[:,2]-box1[:,0]) * (box1[:,3]-box1[:,1])
    box2Area = (box2[:,2]-box2[:,0]) * (box2[:,3]-box2[:,1])
    
    iou = interArea / (box1Area + box2Area - interArea + 1e-6)
    return iou

# ----------------------
# Segmentation Metrics
# ----------------------
def mask_iou(pred_mask, true_mask):
    pred = (torch.sigmoid(pred_mask) > 0.5).float()
    intersection = (pred * true_mask).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + true_mask.sum(dim=(1,2,3)) - intersection
    return (intersection / (union + 1e-6)).mean().item()

class DiceCoeff(nn.Module):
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
        return dice.mean().item()

# ----------------------
# Classification Metrics
# ----------------------
def top1_accuracy(preds, labels):
    return (preds.argmax(dim=1) == labels).float().mean().item()

def macro_f1(preds, labels):
    return f1_score(labels.cpu(), preds.argmax(dim=1).cpu(), average="macro")

def confusion(preds, labels):
    return confusion_matrix(labels.cpu(), preds.cpu())


def cxcywh_to_xyxy(boxes):
    """
    boxes: (B,4) in (cx, cy, w, h), normalized
    returns: (B,4) in (x1, y1, x2, y2), normalized
    """
    cx, cy, w, h = boxes.unbind(dim=1)

    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h

    return torch.stack([x1, y1, x2, y2], dim=1).clamp(0, 1)


def masks_to_boxes(masks):
    """
    masks: (B, 1, H, W) binary
    returns: (B, 4) in xyxy normalized [0,1]
    """
    B, _, H, W = masks.shape
    boxes = torch.zeros((B, 4), device=masks.device)

    for i in range(B):
        ys, xs = torch.where(masks[i, 0] > 0)
        if len(xs) == 0:
            continue

        x1 = xs.min().float() / W
        y1 = ys.min().float() / H
        x2 = xs.max().float() / W
        y2 = ys.max().float() / H

        boxes[i] = torch.tensor([x1, y1, x2, y2], device=masks.device)

    return boxes

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = nn.functional.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()