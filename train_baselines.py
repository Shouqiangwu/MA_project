import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import torchvision
import torchvision.transforms as T
from torchvision.models import resnet18, mobilenet_v2

# ================= 1. 内置 Mini-ViT (32x32适配版) =================
# 直接把类定义在这里，确保所有文件都能调用
class MiniViT(nn.Module):
    def __init__(self, image_size=32, patch_size=4, num_classes=10, dim=192, depth=9, heads=12, mlp_dim=768,
                 dropout=0.1, emb_dropout=0.1):
        super().__init__()
        assert image_size % patch_size == 0, 'Image dimensions must be divisible by the patch size.'
        num_patches = (image_size // patch_size) ** 2
        patch_dim = 3 * patch_size ** 2

        self.patch_size = patch_size
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.patch_to_embedding = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim, dropout=dropout,
                                       activation='gelu', batch_first=True),
            num_layers=depth
        )

        self.to_cls_token = nn.Identity()

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, img):
        p = self.patch_size
        x = img.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).contiguous().view(img.shape[0], -1, p * p * 3)
        x = self.patch_to_embedding(x)
        b, n, _ = x.shape
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)
        x = self.transformer(x)
        x = self.to_cls_token(x[:, 0])
        return self.mlp_head(x)

# ================= 2. 全局随机种子控制 =================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ================= 3. 构建模型 (关键接口) =================
def build_model(name: str, num_classes: int = 10) -> nn.Module:
    """
    根据字符串名称构建模型
    """
    name = name.lower()

    # -------- ResNet --------
    if name in ["resnet18", "resnet-18"]:
        # 注意：这里我们用未预训练的，因为我们要从头蒸馏
        net = resnet18(pretrained=False)
        net.fc = nn.Linear(512, num_classes)
        return net

    # -------- MobileNet --------
    if name in ["mobilenetv2", "mobilenet_v2", "mobilenet-v2"]:
        net = mobilenet_v2(pretrained=False)
        # MobileNetV2 的分类器最后一层是 classifier[1]
        net.classifier[1] = nn.Linear(1280, num_classes)
        return net

    # -------- ViT (Mini) --------
    if "vit" in name:
        # 只要名字带 vit，就返回我们的特供版
        return MiniViT(num_classes=num_classes)

    raise RuntimeError(f"模型构建失败，未知的模型名称: {name}")

# ================= 4. 测试集准确率计算 =================
def accuracy(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return correct / total