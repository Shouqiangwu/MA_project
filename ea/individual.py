from dataclasses import dataclass
from typing import Dict, Any
import torch

@dataclass
class Individual:
    # 核心基因：不再是 images，而是 w 潜变量
    # Shape: [IPC, num_ws, 512] (对应一个 Class 下的 IPC 张图)
    w: torch.Tensor 
    
    # 标签：存一下这个个体属于哪个类 (0-9)
    # Shape: [IPC] (虽然同类，但为了兼容性保留维度)
    labels: torch.Tensor 
    
    fitness: float = float("-inf")
    eval_info: Dict[str, Any] = None

    def to(self, device):
        self.w = self.w.to(device)
        self.labels = self.labels.to(device)
        return self

# 初始化函数移到了 main.py 中统一处理，因为需要依赖 G