# all required metrics (det/seg/cls)

# evaluate.py
import torch
from tqdm import tqdm
from utils import bbox_iou, mask_iou, DiceCoeff, top1_accuracy, macro_f1, confusion
from model import HandGestureMultiTaskNet
from dataloader import build_train_val_loaders, build_annotated_train_val_loaders
from utils import cxcywh_to_xyxy, masks_to_boxes
# from visualize import Visualizer

@torch.no_grad()
def evaluate_model(model, dataloader, device):
    model.eval()
    dice = DiceCoeff()

    det_ious = []
    det_accs = []
    seg_ious = []
    seg_dices = []
    cls_top1 = []
    cls_f1 = []

    all_preds = []
    all_labels = []

    for batch in tqdm(dataloader, desc="Evaluating"):
        rgb = batch["rgb"].to(device)
        depth = batch["depth"].to(device)
        boxes_gt = batch["boxes"].to(device)
        masks_gt = batch["masks"].to(device)
        labels = batch["labels"].to(device)

        x = torch.cat([rgb, depth], dim=1)
        outputs = model(x)

        # ---------------- Detection ----------------
        # Threshold predicted mask
        mask_probs = torch.sigmoid(outputs["masks"])
        mask_bin = (mask_probs > 0.5).float()

        # Derive boxes from masks
        pred_boxes = masks_to_boxes(mask_bin)
        ious = bbox_iou(pred_boxes, boxes_gt)
        det_ious.append(ious.mean().item())
        det_accs.append((ious >= 0.5).float().mean().item())

        # ---------------- Segmentation ----------------
        seg_ious.append(mask_iou(outputs["masks"], masks_gt))
        seg_dices.append(dice(outputs["masks"], masks_gt))

        # ---------------- Classification ----------------
        preds = outputs["classes"].argmax(dim=1)
        cls_top1.append((preds == labels).float().mean().item())
        cls_f1.append(macro_f1(outputs["classes"], labels))

        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    metrics = {
        "det_acc@0.5": sum(det_accs) / len(det_accs),
        "det_mean_iou": sum(det_ious) / len(det_ious),
        "seg_mean_iou": sum(seg_ious) / len(seg_ious),
        "seg_dice": sum(seg_dices) / len(seg_dices),
        "cls_top1_acc": sum(cls_top1) / len(cls_top1),
        "cls_macro_f1": sum(cls_f1) / len(cls_f1),
        "confusion_matrix": confusion(all_preds, all_labels),
    }

    return metrics

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = build_annotated_train_val_loaders("/cs/student/project_msc/2025/rai/jesusr01/object_detection/CW1/dataset/CW1/dataset/RGB_depth_annotations/")
    model = HandGestureMultiTaskNet(num_classes=10).to(device)
    model.load_state_dict(torch.load("weights/best_model_semi_v1.pth",map_location=device))
    metrics = evaluate_model(model, val_loader, device)
    print(metrics)
    
if __name__ == "__main__":
    main()
