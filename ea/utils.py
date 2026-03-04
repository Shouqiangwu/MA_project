import sys
import os

# ----------------- 强力调试与路径修复开始 -----------------
print("正在尝试定位 StyleGAN 文件夹...")

# 1. 找到 code7 的根目录
# utils.py 在 code7/ea/utils.py，所以要往上跳两级
current_file_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_file_path))
print(f"项目根目录是: {project_root}")

# 2. 拼凑 StyleGAN 的路径
stylegan_path = os.path.join(project_root, 'stylegan2-ada-pytorch')
print(f"代码认为 StyleGAN 应该在这里: {stylegan_path}")

# 3. 检查这个路径存不存在
if os.path.exists(stylegan_path):
    print("✅ 成功找到 StyleGAN 文件夹！")
    # 检查里面有没有 dnnlib
    if os.path.exists(os.path.join(stylegan_path, 'dnnlib')):
        print("✅ 文件夹内容看起来也是对的 (发现了 dnnlib)。")
    else:
        print("❌ 警告：找到了文件夹，但里面没有 dnnlib！你是不是多套了一层文件夹？")
else:
    print(f"❌ 严重错误：电脑上找不到这个文件夹！请检查你是不是没下载，或者名字叫 stylegan2-ada-pytorch-main ？")

# 4. 把路径加入 Python 搜索列表
if stylegan_path not in sys.path:
    sys.path.insert(0, stylegan_path)
    print("已将该路径加入 sys.path。")

print("--------------------------------------------------")
# ----------------- 强力调试与路径修复结束 -----------------

import torch
import torch.nn as nn

try:
    import dnnlib
    import legacy
    print("🎉 恭喜！import dnnlib 和 import legacy 成功了！")
except ImportError as e:
    print(f"💀 还是报错了：{e}")
    print("请截图这段输出发给我。")
    sys.exit(1)

# =========================================================
# 1. StyleGAN 模型加载器 (帮你处理所有接口问题)
# =========================================================
def load_stylegan_generator(network_pkl_url: str, stylegan_repo_path: str = "./stylegan2-ada-pytorch"):
    """
    加载 StyleGAN2-ADA 生成器。
    """
    # 临时把 stylegan 仓库加入路径，以便 import 其中的模块
    if stylegan_repo_path not in sys.path:
        sys.path.append(stylegan_repo_path)
    
    print(f'Loading StyleGAN network from "{network_pkl_url}"...')
    device = torch.device('cuda')
    
    # 官方加载逻辑
    with dnnlib.util.open_url(network_pkl_url) as f:
        G = legacy.load_network_pkl(f)['G_ema'].to(device)
    
    # 冻结模型，只推理
    G.eval()
    G.requires_grad_(False)
    
    return G

# =========================================================
# 2. W 空间操作工具 (截断与初始化)
# =========================================================
def get_w_avg(G, device):
    """
    获取 W 空间的平均潜码 (用于 Truncation)。
    G.mapping.w_avg 只有在训练时更新，直接读取即可。
    """
    return G.mapping.w_avg.clone().to(device)

def get_initial_w(G, batch_size, device, class_idx, truncation_psi=0.7):
    """
    生成经过截断 (Truncation) 处理的初始 W 潜码。
    这是初始化的关键：不要从随机 Z 开始，要从“好区域”开始。
    """
    # 1. 先生成 Z
    z = torch.randn(batch_size, G.z_dim, device=device)
    
    # 2. 准备标签 (Condition)
    label = torch.zeros([batch_size, G.c_dim], device=device)
    if G.c_dim > 0 and class_idx is not None:
        label[:, class_idx] = 1
    
    # 3. 映射 Z -> W
    w = G.mapping(z, label)
    
    # 4. 手动执行 Truncation (公式: w' = w_avg + psi * (w - w_avg))
    w_avg = get_w_avg(G, device)
    w_avg = w_avg.reshape(1, 1, 512) # [1, 1, 512]
    
    # w 的形状通常是 [N, num_ws, 512]，我们需要广播
    w = w_avg + (w - w_avg) * truncation_psi
    
    return w

# =========================================================
# 3. 进化算子 (替代 cross_mu.py 和 schedule.py)
# =========================================================
def get_current_noise_std(gen: int, total_gen: int, start_std: float = 0.1, end_std: float = 0.01) -> float:
    """
    线性衰减的变异强度 schedule
    """
    progress = gen / max(1, total_gen - 1)
    return start_std + (end_std - start_std) * progress

def crossover_w(w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """
    W 空间交叉：简单的加权平均
    """
    # 生成随机权重 alpha in [0, 1]
    alpha = torch.rand(1, device=w1.device)
    # 广播 alpha 以匹配 w 的形状
    return alpha * w1 + (1 - alpha) * w2

def mutate_w(w: torch.Tensor, noise_std: float) -> torch.Tensor:
    """
    W 空间变异：添加高斯噪声
    """
    noise = torch.randn_like(w) * noise_std
    return w + noise