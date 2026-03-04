from typing import Dict, List, Tuple

import torchvision
import torchvision.transforms as T
from torch.utils.data import Dataset
# ea/data.py
from typing import Dict, List
import random
import torch
from torch.utils.data import Dataset


def get_cifar10_raw_and_test_norm(data_dir: str):
    """
    返回：
      train_raw：用于初始化个体（像素 in [0,1]）
      它确实来自 CIFAR-10 的 training split，所以名字里有 train，但加了一个非常关键的限定：raw，raw 在你这个系统里的真实含义是：未做 normalize 的原始像素版本，仅用于构造/初始化候选个体
      test_norm：用于评估准确率（normalize 后，与 baseline 一致）
      mean/std：用于候选样本包训练时 normalize
      mean/std 是在像素已归一化到 [0,1] 后，对 CIFAR-10 训练集所有图像 按 RGB 通道 统计得到的 均值（mean）和标准差（std）
    """
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    raw_tf = T.Compose([T.ToTensor()])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    train_raw = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=raw_tf
    )
    test_norm = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_tf
    )
    print('train_raw, test_norm, mean, std',train_raw, test_norm, mean, std)
    return train_raw, test_norm, mean, std




def build_class_index(ds: Dataset, num_classes: int = 10) -> Dict[int, List[int]]:
    """
    输入：
        ds: CIFAR10 train_raw 数据集（transform=ToTensor，raw）
    输出：
        class_index: dict[int, list[int]]
            class_id -> 该类在 ds 中的样本下标列表

    CHANGED: 明确按 class 分组，供“同类初始化/同类交叉”使用
    """
    class_index = {c: [] for c in range(num_classes)}
    # CIFAR10: ds.targets 是 list[int] (torchvision)
    targets = ds.targets if hasattr(ds, "targets") else [ds[i][1] for i in range(len(ds))]
    for i, y in enumerate(targets):
        class_index[int(y)].append(i)
    return class_index


def sample_images_per_class(
    ds: Dataset,
    class_index: Dict[int, List[int]],
    ipc: int,
    rng: random.Random,
    num_classes: int = 10,
) -> torch.Tensor:
    """
    输出：
        images: torch.Tensor, shape [C, IPC, 3, H, W]  (raw in [0,1])

    NEW: 每个类独立采样 IPC 张，组成一个个体的 images（按类分块）
    """
    per_class_imgs = []
    for c in range(num_classes):
        idxs = rng.sample(class_index[c], ipc)
        imgs = [ds[i][0] for i in idxs]  # ds[i] -> (x, y)
        per_class_imgs.append(torch.stack(imgs, dim=0))  # [IPC, 3, H, W]
    return torch.stack(per_class_imgs, dim=0)  # [C, IPC, 3, H, W]


def make_labels_grid(ipc: int, num_classes: int = 10) -> torch.Tensor:
    """
    输出：
        labels: torch.Tensor, shape [C, IPC], int64

    NEW: labels 与 images 的类分块完全对齐
    """
    labels = torch.arange(num_classes, dtype=torch.long).view(num_classes, 1).repeat(1, ipc)
    return labels

