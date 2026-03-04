# OOD Architecture Evaluation

Evaluates distilled datasets on architectures **unseen during EA evolution**.

## OOD Models
- **DenseNet-121**: Dense connectivity (~8M params), torchvision built-in
- **VisionMamba**: Selective State Space Model (~2.8M params), pure PyTorch (no mamba-ssm needed)

## EA Training Models (for reference, NOT used here)
- ResNet-18, MobileNetV2, MiniViT

## Usage on Cluster

```bash
# Evaluate all IPCs (10, 20, 30, 50) — auto-detects best_w.pt paths
python evaluate_ood.py

# Evaluate specific IPCs only
python evaluate_ood.py --ipc 10 50

# Override EA base directory
python evaluate_ood.py --ea_base /data/code8_light --ipc 10 20 30 50
```

## Default Cluster Paths (auto-resolved)

| IPC | EA best_w.pt |
|-----|-------------|
| 10  | `/data/code8_light/logs_ipc10/best_w.pt` |
| 20  | `/data/code8_light/logs_ipc20/best_w.pt` |
| 30  | `/data/code8_light/logs_ipc30/best_w.pt` |
| 50  | `/data/code8_light/best_w.pt` |

Baselines: `/data/code8_light/Comparative_test/distilled_data/{dc,dm,mtt}/ipc{10,20,30,50}/`

## Output
- Console table with per-method, per-model accuracy
- `ood_results.json` with all results
