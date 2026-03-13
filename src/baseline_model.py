# detection + segmentation + classification model(s)
# model.py

"""
SharedEncoder
 ├─ ConvBlock x4
 └─ FeatureMap

DetectionHead
 └─ FC → (cx, cy, w, h)

SegmentationHead
 └─ Upsample → Conv → Mask logits

ClassificationHead
 └─ GAP → FC → 10 classes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels,
                 kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        self.bn = nn.GroupNorm(8, out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

'''
2. Shared Encoder (RGB-D → Feature Map)

Input: (B, 4, H, W)
Output: (B, C, H/16, W/16)
'''    
class SharedEncoder(nn.Module):
    def __init__(self, in_channels=4):
        super().__init__()

        self.block1 = nn.Sequential(
            ConvBlock(in_channels, 32),
            ConvBlock(32, 32),
            nn.MaxPool2d(2)  # H/2
        )

        self.block2 = nn.Sequential(
            ConvBlock(32, 64),
            ConvBlock(64, 64),
            nn.MaxPool2d(2)  # H/4
        )

        self.block3 = nn.Sequential(
            ConvBlock(64, 128),
            ConvBlock(128, 128),
            nn.MaxPool2d(2)  # H/8
        )

        self.block4 = nn.Sequential(
            ConvBlock(128, 256),
            ConvBlock(256, 320),
            nn.MaxPool2d(2)  # H/16
        )

    def forward(self, x):
        f1 = self.block1(x)  # H/2
        f2 = self.block2(f1) # H/4
        f3 = self.block3(f2) # H/8
        f4 = self.block4(f3) # H/16
        return f1, f2, f3, f4

'''
3. Detection Head (Bounding Box Regression)

Predict normalized bounding box:

(cx, cy, w, h) ∈ [0, 1]
'''
class DetectionHead(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBlock(in_channels, 128),
            nn.Conv2d(128, 4, kernel_size=1)
        )

    def forward(self, features):
        x = self.conv(features)           # (B, 4, H/16, W/16)
        x = x.mean(dim=[2, 3])            # spatial average
        return torch.sigmoid(x)
    
    
'''
4. Segmentation Head (Pixel-wise Mask)

Upsamples back to input resolution.
'''
class SegmentationHead(nn.Module):
    def __init__(self):
        super().__init__()

        self.up1 = nn.ConvTranspose2d(320, 128, 2, 2)
        self.conv1 = ConvBlock(128 + 128, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.conv2 = ConvBlock(64 + 64, 64)

        self.up3 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.conv3 = ConvBlock(32 + 32, 32)

        self.up4 = nn.ConvTranspose2d(32, 16, 2, 2)
        self.conv4 = ConvBlock(16 + 32, 16)

        self.out_conv = nn.Conv2d(16, 1, 1)

    def forward(self, f1, f2, f3, f4):
        x = self.up1(f4)
        x = self.conv1(torch.cat([x, f3], dim=1))

        x = self.up2(x)
        x = self.conv2(torch.cat([x, f2], dim=1))

        x = self.up3(x)
        x = self.conv3(torch.cat([x, f1], dim=1))

        x = self.up4(x)
        return self.out_conv(x)

'''
5. Classification Head (10 Gestures)
'''
class ClassificationHead(nn.Module):
    def __init__(self, in_channels, num_classes=10):
        super().__init__()
        self.conv = ConvBlock(in_channels, 256)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, features):
        x = self.conv(features)   # ✅ reduce 320 → 256
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        logits = self.fc(x)
        return logits
    

'''
Full pipeline with CNN shared encoder + task specific 
heads (detection, segmentation, classifcation)
'''
class HandGestureMultiTaskNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.encoder = SharedEncoder(in_channels=4)

        self.det_head = DetectionHead(in_channels=320)
        self.seg_head = SegmentationHead()
        self.cls_head = ClassificationHead(in_channels=320,
                                            num_classes=num_classes)

    def forward(self, x):
        f1, f2, f3, f4 = self.encoder(x)

        box = self.det_head(f4)
        mask_logits = self.seg_head(f1, f2, f3, f4)
        class_logits = self.cls_head(f4)

        if not hasattr(self, "_debug_printed"):
            print("\n[MODEL DEBUG]")
            print("f1:", f1.shape)
            print("f2:", f2.shape)
            print("f3:", f3.shape)
            print("f4:", f4.shape)
            print("Boxes:", box.shape)
            print("Masks:", mask_logits.shape)
            print("Classes:", class_logits.shape)
            self._debug_printed = True

        return {
            "boxes": box,
            "masks": mask_logits,
            "classes": class_logits
        }
        

