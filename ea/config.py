from dataclasses import dataclass
from typing import Tuple

@dataclass
class EvalCfg:
    # ✅ 1. 模型列表：加入了 vit_tiny 和 mobilenet_v2，去掉了 convnet (先不跑)
    model_names: Tuple[str, str, str] = ("resnet18", "vit_tiny", "mobilenet_v2")
    
    # ✅ 2. 评估种子：全局指定 2025 和 2026
    seeds: Tuple[int, int] = (2025, 2026)
    
    steps: int = 500
    batch_size: int = 128 # 调大一点，因为现在是在 CPU 上 DataLoader
    train_lr: float = 0.01
    
    # 鲁棒性分数的系数
    alpha: float = 1.0  # CVaR 权重
    beta: float = 1.0   # 方差惩罚权重
    gamma: float = 0.05  # 分布匹配奖励权重