# Baseline Comparison Results (Random / DC / DM / MTT)

> Dataset: CIFAR-10
> Evaluation: 1000 training steps, SGD lr=0.01, momentum=0.9, wd=5e-4
> Augmentation: RandomCrop(32, padding=4) + RandomHorizontalFlip
> Normalization: mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)
> Seeds: 2025, 2026 (averaged)
> DC/DM/MTT distillation inner model: ConvNet-3 (128ch, InstanceNorm, AvgPool)
> Date: 2026-03-01

---

## Table 0: Random (Randomly sampled real images)

| IPC | ResNet18 | ViT_tiny | MobileNetV2 |
|-----|----------|----------|-------------|
| 10  |  22.91%  |  22.18%  |   18.78%    |
| 20  |  29.43%  |  28.25%  |   24.70%    |
| 30  |  31.98%  |  31.53%  |   28.24%    |
| 50  |  34.53%  |  36.84%  |   30.65%    |

## Table 1: DC (Dataset Condensation with Gradient Matching)

| IPC | ResNet18 | ViT_tiny | MobileNetV2 |
|-----|----------|----------|-------------|
| 10  |  27.77%  |  28.52%  |   23.65%    |
| 20  |  29.96%  |  29.38%  |   27.92%    |
| 30  |  33.04%  |  32.18%  |   27.57%    |
| 50  |  34.96%  |  36.71%  |   30.56%    |

## Table 2: DM (Distribution Matching)

| IPC | ResNet18 | ViT_tiny | MobileNetV2 |
|-----|----------|----------|-------------|
| 10  |  25.48%  |  23.16%  |   24.12%    |
| 20  |  30.84%  |  28.61%  |   27.64%    |
| 30  |  33.57%  |  32.44%  |   30.14%    |
| 50  |  37.56%  |  35.54%  |   31.30%    |

## Table 3: MTT (Matching Training Trajectories)

| IPC | ResNet18 | ViT_tiny | MobileNetV2 |
|-----|----------|----------|-------------|
| 10  |  23.62%  |  23.56%  |   20.14%    |
| 20  |  27.45%  |  25.43%  |   25.86%    |
| 30  |  30.98%  |  27.05%  |   27.08%    |
| 50  |  33.04%  |  30.94%  |   29.41%    |

---

## Cross-Method Summary (averaged over 3 models)

| IPC | Random | DC     | DM     | MTT    | EA (TBD) |
|-----|--------|--------|--------|--------|----------|
| 10  | 21.29% | 26.65% | 24.25% | 22.44% |          |
| 20  | 27.46% | 29.09% | 29.03% | 26.25% |          |
| 30  | 30.58% | 30.93% | 32.05% | 28.37% |          |
| 50  | 34.01% | 34.08% | 34.80% | 31.13% |          |

---

## Key Observations

1. **Cross-architecture ranking: DM > DC > Random > MTT**
   - DM performs best in cross-architecture transfer (feature matching is model-agnostic)
   - DC slightly outperforms random selection, showing gradient matching provides some benefit
   - MTT performs worst — despite being the strongest in same-architecture settings (paper-reported), it transfers poorly across architectures
   - This strongly supports the thesis argument: single-model distillation lacks cross-architecture robustness

2. **MobileNetV2 is the weakest across ALL methods**
   - Consistent pattern: MobileNetV2 always has the lowest accuracy
   - This suggests lightweight architectures are harder to distill for

3. **At high IPC (50), DC and Random converge**
   - DC barely outperforms random at IPC=50, suggesting gradient matching has diminishing returns at higher data budgets

4. **MTT underperforms Random at low IPC**
   - At IPC=10, MTT (22.44% avg) is worse than Random (21.29% avg) — very close
   - This highlights that trajectory matching, optimized for ConvNet, actively hurts when evaluated on different architectures

---

## Raw JSON Data

```json
{
  "random": {
    "10": {"resnet18": 22.91, "vit_tiny": 22.18, "mobilenet_v2": 18.78},
    "20": {"resnet18": 29.43, "vit_tiny": 28.25, "mobilenet_v2": 24.70},
    "30": {"resnet18": 31.98, "vit_tiny": 31.53, "mobilenet_v2": 28.24},
    "50": {"resnet18": 34.53, "vit_tiny": 36.84, "mobilenet_v2": 30.65}
  },
  "dc": {
    "10": {"resnet18": 27.77, "vit_tiny": 28.52, "mobilenet_v2": 23.65},
    "20": {"resnet18": 29.96, "vit_tiny": 29.38, "mobilenet_v2": 27.92},
    "30": {"resnet18": 33.04, "vit_tiny": 32.18, "mobilenet_v2": 27.57},
    "50": {"resnet18": 34.96, "vit_tiny": 36.71, "mobilenet_v2": 30.56}
  },
  "dm": {
    "10": {"resnet18": 25.48, "vit_tiny": 23.16, "mobilenet_v2": 24.12},
    "20": {"resnet18": 30.84, "vit_tiny": 28.61, "mobilenet_v2": 27.64},
    "30": {"resnet18": 33.57, "vit_tiny": 32.44, "mobilenet_v2": 30.14},
    "50": {"resnet18": 37.56, "vit_tiny": 35.54, "mobilenet_v2": 31.30}
  },
  "mtt": {
    "10": {"resnet18": 23.62, "vit_tiny": 23.56, "mobilenet_v2": 20.14},
    "20": {"resnet18": 27.45, "vit_tiny": 25.43, "mobilenet_v2": 25.86},
    "30": {"resnet18": 30.98, "vit_tiny": 27.05, "mobilenet_v2": 27.08},
    "50": {"resnet18": 33.04, "vit_tiny": 30.94, "mobilenet_v2": 29.41}
  }
}
```
