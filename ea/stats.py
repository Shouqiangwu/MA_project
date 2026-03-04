# ea/stats.py
from typing import Dict
import torch


def _flatten_images(images: torch.Tensor) -> torch.Tensor:
    """
    兼容两种输入：
      - [N, 3, H, W]
      - [C, IPC, 3, H, W]
    统一 flatten 成 [N, 3, H, W]
    """
    if images.dim() == 5:  # [C,IPC,3,H,W]
        C, IPC = images.shape[:2]
        return images.reshape(C * IPC, *images.shape[2:])
    return images


def compute_real_stats(train_raw, sample_n: int, rng) -> Dict[str, torch.Tensor]:
    """
    计算真实数据的统计特征 (Mean/Std)
    """
    # 这里假设 train_raw[i][0] 是 [3,H,W] 且像素在 [0,1]
    # 注意：这里计算出的 mean/std 通常在 CPU 上
    idxs = rng.sample(range(len(train_raw)), sample_n)
    xs = torch.stack([train_raw[i][0] for i in idxs], dim=0)  # [N,3,H,W]

    # 按通道统计 -> [3]
    ch_mean = xs.mean(dim=(0, 2, 3))
    ch_std = xs.std(dim=(0, 2, 3), unbiased=False)

    return {"mean": ch_mean, "std": ch_std}


def dist_match_reward(images: torch.Tensor, real_stats: Dict[str, torch.Tensor]) -> float:
    """
    计算分布匹配奖励 (Distribution Matching Reward)
    越像真实数据，奖励越高
    """
    images = _flatten_images(images)  # Ensure [N, 3, H, W]

    # 1. 计算生成图片的统计特征 (在 GPU 上)
    ch_mean = images.mean(dim=(0, 2, 3))
    ch_std = images.std(dim=(0, 2, 3), unbiased=False)

    # ✅ 关键修复：获取当前 images 所在的设备 (cuda:0)
    device = images.device

    # ✅ 关键修复：将 real_stats 搬运到同一个设备
    # 这样无论是 CPU 还是 GPU 都能正常计算，不会报错
    real_mean = real_stats['mean'].to(device)
    real_std = real_stats['std'].to(device)

    # 2. 计算距离 (欧氏距离)
    d_mean = torch.norm(ch_mean - real_mean, p=2)
    d_std = torch.norm(ch_std - real_std, p=2)

    # 3. 转换为奖励 (距离越小，奖励越高)
    # 这里的 -1.0 系数和 log 形式是参考常见做法，也可以用 exp(-dist)
    # 我们用简单的负距离作为奖励
    reward = -(d_mean + d_std).item()

    return reward