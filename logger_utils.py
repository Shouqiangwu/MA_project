import os
import csv
import pandas as pd
import matplotlib.pyplot as plt
import torch

class ExperimentLogger:
    def __init__(self, log_dir="logs", filename="evolution_log.csv"):
        os.makedirs(log_dir, exist_ok=True)
        self.file_path = os.path.join(log_dir, filename)
        self.plot_path = os.path.join(log_dir, "training_curves.png")
        
        # 定义表头
        self.headers = [
            "Generation", "Individual_ID", "Fitness", 
            "ResNet_Score", "ViT_Score", "MobileNet_Score", # 标准化后的得分
            "Best_Norm_Score_Gen", "Best_Norm_Score_Model", # 当代最佳标准化分及其归属
            "Global_Best_Fitness"
        ]
        
        # 如果文件不存在，写入表头
        if not os.path.exists(self.file_path):
            with open(self.file_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self.headers)
        
        self.global_best_fit = float("-inf")

    def log_individual(self, gen, ind_id, fitness, scores_dict, best_norm_curr, best_norm_model):
        """
        实时写入一行数据
        scores_dict: {'resnet18': 0.5, 'vit_tiny': 0.4, ...} (已平均双种子)
        """
        if fitness > self.global_best_fit:
            self.global_best_fit = fitness
            
        row = [
            gen, ind_id, f"{fitness:.4f}",
            f"{scores_dict.get('resnet18', 0):.4f}",
            f"{scores_dict.get('vit_tiny', 0):.4f}",
            f"{scores_dict.get('mobilenet_v2', 0):.4f}",
            f"{best_norm_curr:.4f}",
            best_norm_model,
            f"{self.global_best_fit:.4f}"
        ]
        
        with open(self.file_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)

    def plot_curves(self):
        """
        读取 CSV 并绘制曲线，支持断点后续画
        """
        try:
            df = pd.read_csv(self.file_path)
            if len(df) == 0: return

            # 按代分组，取每一代的最大值
            gen_groups = df.groupby("Generation")
            gens = gen_groups.indices.keys()
            
            # 1. 每一代的最佳 Fitness
            best_fitness_per_gen = gen_groups["Fitness"].max()
            
            # 2. 每一代的最佳标准化得分
            best_norm_per_gen = gen_groups["Best_Norm_Score_Gen"].max()
            
            plt.figure(figsize=(10, 6))
            
            # 绘制 Fitness 曲线
            plt.plot(best_fitness_per_gen.index, best_fitness_per_gen.values, 
                     label='Max Fitness (Robustness)', marker='o', color='blue')
            
            # 绘制 最佳标准化得分 曲线
            plt.plot(best_norm_per_gen.index, best_norm_per_gen.values, 
                     label='Max Normalized Score', marker='s', color='orange', linestyle='--')
            
            plt.title('Evolution Progress: Fitness & Normalized Score')
            plt.xlabel('Generation')
            plt.ylabel('Score')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            plt.savefig(self.plot_path)
            plt.close()
            # print(f"📈 曲线图已更新: {self.plot_path}")
            
        except Exception as e:
            print(f"⚠️ 绘图失败 (可能是数据不足): {e}")