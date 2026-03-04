import os
import sys
import argparse
import json
import random
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torchvision.utils as vutils

# 路径修复
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ea.config import EvalCfg
from ea.data import get_cifar10_raw_and_test_norm
from ea.individual import Individual
from ea.stats import compute_real_stats
from ea.select import select_parents
from ea.utils import (
    load_stylegan_generator, 
    get_initial_w, 
    get_current_noise_std, 
    crossover_w, 
    mutate_w
)
from ea.eval import evaluate_individual
from logger_utils import ExperimentLogger

# ================= 全局 Seed 设置 =================
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    print(f"🔒 Global Seed set to {seed}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stylegan_url", type=str, default="https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/cifar10.pkl")
    ap.add_argument("--repo_path", type=str, default="./stylegan2-ada-pytorch")
    ap.add_argument("--N", type=int, default=50, help="Population size")
    ap.add_argument("--IPC", type=int, default=50, help="Images Per Class")
    ap.add_argument("--G", type=int, default=30, help="Generations")
    ap.add_argument("--mut_start", type=float, default=0.3)
    ap.add_argument("--mut_end", type=float, default=0.05)
    ap.add_argument("--truncation", type=float, default=0.8)
    ap.add_argument("--baselines", type=str, default="baselines.json")
    ap.add_argument("--data_dir", type=str, default="./data")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=2025, help="Global random seed")
    
    args = ap.parse_args()
    
    # 1. 锁定全局随机性
    seed_everything(args.seed)
    device = torch.device(args.device)

    # 2. 初始化日志记录器
    logger = ExperimentLogger(log_dir="logs", filename=f"log_seed{args.seed}.csv")

    # 3. 加载基础设施
    with open(args.baselines, "r") as f:
        baselines = json.load(f)
    
    _, test_norm, mean, std = get_cifar10_raw_and_test_norm(args.data_dir)
    test_loader = torch.utils.data.DataLoader(test_norm, batch_size=256, shuffle=False, num_workers=2)
    
    train_raw, _, _, _ = get_cifar10_raw_and_test_norm(args.data_dir)
    rng = random.Random(args.seed)
    
    # 🚀 优化: 提前将 real_stats 放到 GPU 上
    real_stats = compute_real_stats(train_raw, 2000, rng).to(device)
    
    # 🚀 优化: 加载 G 并直接放到 GPU (不再挪动)
    G = load_stylegan_generator(args.stylegan_url, args.repo_path).to(device)

    # 4. 初始化种群
    pop = []
    print(f"Initializing population (N={args.N})...")
    
    # 这里的 get_initial_w 内部最好确认 w 是在 device 上
    for i in range(args.N):
        ind_w_list = []
        ind_label_list = []
        for c in range(10):
            # 确保 get_initial_w 返回的 w 在 device 上
            w = get_initial_w(G, args.IPC, device, class_idx=c, truncation_psi=args.truncation)
            lbl = torch.full((args.IPC,), c, dtype=torch.long, device=device)
            ind_w_list.append(w)
            ind_label_list.append(lbl)
        
        final_w = torch.cat(ind_w_list, dim=0)
        final_labels = torch.cat(ind_label_list, dim=0)
        pop.append(Individual(w=final_w, labels=final_labels))

    eval_cfg = EvalCfg()

    # 5. 进化循环
    for gen in range(args.G):
        print(f"\n=== Generation {gen} Evaluation ===")
        
        # --- A. 评估 ---
        for idx, ind in enumerate(pop):
            if ind.fitness == float("-inf"):
                # 评估 (此时 G, real_stats 都在 GPU 上)
                fit = evaluate_individual(ind, G, eval_cfg, baselines, test_loader, mean, std, device, real_stats)
                
                info = ind.eval_info
                logger.log_individual(
                    gen=gen, 
                    ind_id=idx, 
                    fitness=fit, 
                    scores_dict=info['per_model_scores'],
                    best_norm_curr=info['best_norm_val'],
                    best_norm_model=info['best_norm_model']
                )
                
                print(f"  > Ind {idx}: Fit={fit:.4f} | TopScore={info['best_norm_val']:.4f} ({info['best_norm_model']})")

        # 更新曲线图
        logger.plot_curves()

        # 排序
        pop.sort(key=lambda x: x.fitness, reverse=True)
        best_ind = pop[0]
        print(f"Gen {gen} Best Fitness: {best_ind.fitness:.4f}")

        # ✅ 保存当代最佳图片 (全 GPU 操作)
        with torch.no_grad():
            # G 已经在 device 上了，不需要 move
            vis_w = best_ind.w[:64].to(device)
            imgs = G.synthesis(vis_w, noise_mode='const', force_fp32=True)
            imgs = (imgs + 1) * 0.5
            imgs = torch.clamp(imgs, 0, 1)
            vutils.save_image(imgs, f"logs/best_img_gen_{gen}.png", nrow=8, padding=2)
            # ❌ 删除了 G.to('cpu')
            
        # 保存最佳权重 (只有这里需要 cpu() 存盘)
        torch.save(best_ind.w.cpu(), "best_w.pt")

        if gen == args.G - 1:
            break

        # --- B. 繁殖 ---
        elite_size = max(1, int(args.N * 0.2))
        elites = pop[:elite_size]
        parents = select_parents(pop, num_pairs=args.N - elite_size, temperature=1.0, rng=rng)
        
        next_gen = []
        current_std = get_current_noise_std(gen, args.G, args.mut_start, args.mut_end)
        
        for p1, p2 in parents:
            # 确保交叉和变异后的 w 依然在 GPU 上
            child_w = crossover_w(p1.w, p2.w)
            child_w = mutate_w(child_w, current_std) 
            next_gen.append(Individual(w=child_w, labels=p1.labels.clone()))
            
        pop = elites + next_gen

    print("Evolution Finished.")

if __name__ == "__main__":
    main()