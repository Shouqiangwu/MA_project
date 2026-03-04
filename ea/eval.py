import sys
import os
import torch
import torch.nn as nn
import gc
import numpy as np
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, TensorDataset

# 路径修复
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path: sys.path.insert(0, root_dir)
if current_dir not in sys.path: sys.path.insert(0, current_dir)

try:
    from ea.config import EvalCfg
    from ea.stats import dist_match_reward
except ImportError:
    import config
    EvalCfg = config.EvalCfg
    from stats import dist_match_reward

try:
    from train_baselines import set_seed, build_model, accuracy
except ImportError:
    sys.path.append("..")
    from train_baselines import set_seed, build_model, accuracy


def evaluate_individual(
        ind, G, eval_cfg, baselines, test_loader, mean, std, device, real_stats
) -> float:
    # ---------------------------------------------------------
    # 🚀 优化 1: 保持 G 在 GPU 上，不要挪回 CPU
    # ---------------------------------------------------------
    G.to(device) 
    
    # 1. 生成图片 (全在 GPU 上进行)
    with torch.no_grad():
        # w 可能是 CPU tensor，先移到 GPU
        w_gpu = ind.w.to(device)
        synth_images = G.synthesis(w_gpu, noise_mode='const', force_fp32=False)
        synth_images = (synth_images + 1) * 0.5
        synth_images = torch.clamp(synth_images, 0, 1)

    # 此时 synth_images 已经在 GPU 上了 [N, 3, 32, 32]
    # 我们不需要 clone 到 CPU，直接用引用即可
    train_imgs = synth_images # 保持在 GPU
    train_labels = ind.labels.to(device)

    # ---------------------------------------------------------
    # 🚀 优化 2: GPU 上的极速数据增强
    # 使用 nn.Sequential 代替 transforms.Compose，避免 ToPILImage
    # ---------------------------------------------------------
    aug_transform = nn.Sequential(
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ).to(device)

    # 预先处理 Normalization 的参数
    mean_tensor = torch.tensor(mean).view(1, 3, 1, 1).to(device)
    std_tensor = torch.tensor(std).view(1, 3, 1, 1).to(device)

    # 创建数据集，直接吞 GPU Tensor
    # 使用 TensorDataset 比自定义 Dataset 更快，因为它纯 C++ 实现
    train_ds = TensorDataset(train_imgs, train_labels)

    # num_workers=0 是必须的，因为数据已经在 GPU 上，不能用多进程
    train_loader = DataLoader(train_ds, batch_size=eval_cfg.batch_size, shuffle=True, num_workers=0)

    # 3. 评估循环
    baseline_val = baselines["baseline_random_guess"]
    upper_map = baselines["upper"]

    all_norm_scores = []
    per_model_scores = {}

    best_norm_val = float("-inf")
    best_norm_model = "None"

    for mname in eval_cfg.model_names:
        model_scores = []
        for seed in eval_cfg.seeds:
            set_seed(seed)
            model = build_model(mname, num_classes=10).to(device)
            model.train()
            optimizer = torch.optim.SGD(model.parameters(), lr=eval_cfg.train_lr, momentum=0.9)
            criterion = torch.nn.CrossEntropyLoss()

            iter_loader = iter(train_loader)
            
            for _ in range(eval_cfg.steps):
                try:
                    # x, y 已经在 GPU 上了
                    x, y = next(iter_loader)
                except StopIteration:
                    iter_loader = iter(train_loader)
                    x, y = next(iter_loader)

                # 🚀 优化 3: 在 Batch 级别应用增强 (极快)
                # 不需要在 Dataset 里一个个做
                with torch.no_grad():
                    x = aug_transform(x)
                    x = (x - mean_tensor) / std_tensor

                optimizer.zero_grad()
                output = model(x)
                loss = criterion(output, y)
                loss.backward()
                optimizer.step()

            # 评估
            acc = accuracy(model, test_loader, device)

            # 标准化
            upper = upper_map.get(mname, 1.0)
            norm_score = (acc - baseline_val) / (upper - baseline_val + 1e-8)

            all_norm_scores.append(norm_score)
            model_scores.append(norm_score)

            if norm_score > best_norm_val:
                best_norm_val = norm_score
                best_norm_model = mname

            del model, optimizer
            # torch.cuda.empty_cache() # 频繁调用清空缓存反而会慢，A100 显存够用，注释掉

        per_model_scores[mname] = np.mean(model_scores)

    # 4. 统计计算
    sorted_scores = sorted(all_norm_scores)
    cvar_val = np.mean(sorted_scores[:4]) 
    avg_var = np.var(all_norm_scores)
    
    # 只有这里需要 detach 计算 reward，避免梯度图过大
    dm_reward = dist_match_reward(synth_images.detach(), real_stats)

    final_score = eval_cfg.alpha * cvar_val - eval_cfg.beta * avg_var + eval_cfg.gamma * dm_reward

    ind.fitness = final_score
    ind.eval_info = {
        "cvar": cvar_val,
        "score": final_score,
        "per_model_scores": per_model_scores,
        "best_norm_val": best_norm_val,
        "best_norm_model": best_norm_model
    }

    # 清理引用，但不强行 GC，交给 Python 自己处理
    del synth_images, train_ds, train_loader
    
    return final_score