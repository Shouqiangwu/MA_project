"""
OOD (Out-of-Distribution) Architecture Evaluation Script.

Evaluates ALL methods (EA, DC, DM, MTT, Random) on architectures UNSEEN during
EA evolution (DenseNet-121, VisionMamba) using the same protocol as the main experiments.

Usage (on cluster):
    # Evaluate all IPCs (auto-detects best_w.pt paths)
    python evaluate_ood.py

    # Evaluate specific IPCs
    python evaluate_ood.py --ipc 10 50

    # Custom EA base directory
    python evaluate_ood.py --ea_base /data/code8_light --ipc 10 20 30 50
"""
import os, sys, argparse, json
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T
from torchvision.models import densenet121

# Add parent directories to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
stylegan_dir = os.path.join(parent_dir, 'stylegan2-ada-pytorch')
# Also check cluster path
cluster_stylegan = '/data/code8_light/stylegan2-ada-pytorch'
for d in [current_dir, parent_dir, stylegan_dir, cluster_stylegan]:
    if d not in sys.path and os.path.isdir(d):
        sys.path.insert(0, d)

from vision_mamba import vision_mamba_small

# ==================== Constants ====================
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

# Cluster path mapping: IPC -> best_w.pt path
EA_W_PATHS = {
    10: '/data/code8_light/logs_ipc10/best_w.pt',
    20: '/data/code8_light/logs_ipc20/best_w.pt',
    30: '/data/code8_light/logs_ipc30/best_w.pt',
    50: '/data/code8_light/best_w.pt',
}
DEFAULT_BASELINE_DIR = '/data/code8_light/Comparative_test'
DEFAULT_DATA_DIR = '/data/code8_light/data'


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================== OOD Model Builders ====================
def build_ood_model(name, num_classes=10):
    """Build an OOD evaluation model (unseen during EA evolution)."""
    name = name.lower()
    if name == 'densenet121':
        net = densenet121(weights=None)
        net.classifier = nn.Linear(net.classifier.in_features, num_classes)
        return net
    elif name == 'vision_mamba':
        return vision_mamba_small(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown OOD model: {name}")


# ==================== Dataset ====================
class AugmentedTensorDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images  # (N, 3, 32, 32) in [0, 1]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


# ==================== Data Loading ====================
def load_ea_data(w_path, device):
    """Load EA distilled data from best_w.pt via StyleGAN2 decoding."""
    import dnnlib, legacy

    print(f"  Loading StyleGAN2-ADA generator...")
    network_pkl = "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/cifar10.pkl"
    with dnnlib.util.open_url(network_pkl) as f:
        G = legacy.load_network_pkl(f)['G_ema'].to(device)

    print(f"  Loading best_w from {w_path}...")
    data = torch.load(w_path, map_location=device)
    if isinstance(data, dict) and 'w' in data:
        ws, labels = data['w'], data['labels']
    elif hasattr(data, 'w'):
        ws, labels = data.w, data.labels
    else:
        ws = data
        ipc = ws.shape[0] // 10
        labels = torch.arange(10).repeat_interleave(ipc).long().to(device)

    print(f"  W shape: {ws.shape}, generating images...")
    with torch.no_grad():
        imgs = G.synthesis(ws.to(device), noise_mode='const', force_fp32=True)
        imgs = ((imgs + 1) * 0.5).clamp(0, 1)

    del G
    torch.cuda.empty_cache()
    return imgs.cpu(), labels.cpu()


def load_baseline_data(method, ipc, baseline_dir):
    """Load DC/DM/MTT distilled data."""
    img_path = os.path.join(baseline_dir, f"distilled_data/{method}/ipc{ipc}/images.pt")
    lbl_path = os.path.join(baseline_dir, f"distilled_data/{method}/ipc{ipc}/labels.pt")
    if not os.path.exists(img_path):
        return None, None
    images = torch.load(img_path, map_location='cpu')
    labels = torch.load(lbl_path, map_location='cpu')
    return images, labels


def load_random_data(ipc, data_dir):
    """Load random real images as baseline."""
    dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True)
    # Direct numpy access — much faster than iterating with ToTensor
    all_imgs = torch.tensor(dataset.data, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0  # (50000,3,32,32)
    all_labels = torch.tensor(dataset.targets, dtype=torch.long)

    set_seed(2025)  # Fixed seed for reproducibility
    images, labels = [], []
    for c in range(10):
        mask = (all_labels == c).nonzero(as_tuple=True)[0]
        idx = mask[torch.randperm(len(mask))[:ipc]]
        images.append(all_imgs[idx])
        labels.append(torch.full((ipc,), c, dtype=torch.long))
    return torch.cat(images), torch.cat(labels)


# ==================== Training & Evaluation ====================
def train_and_eval(model_name, train_images, train_labels, test_loader,
                   device, steps=1000, lr=0.01, batch_size=128):
    """Train an OOD model on distilled data and return test accuracy."""
    net = build_ood_model(model_name).to(device)
    net.train()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    # Normalize + augmentation on GPU
    mean_t = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1).to(device)
    std_t = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1).to(device)
    aug = nn.Sequential(
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
    ).to(device)

    imgs = train_images.to(device)
    lbls = train_labels.to(device)
    n = imgs.shape[0]

    for step in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), device=device)
        x = imgs[idx]
        y = lbls[idx]
        with torch.no_grad():
            x = aug(x)
            x = (x - mean_t) / std_t
        optimizer.zero_grad()
        criterion(net(x), y).backward()
        optimizer.step()

    # Evaluate
    net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = net(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total


# ==================== Main ====================
def main():
    parser = argparse.ArgumentParser(description='OOD Architecture Evaluation')
    parser.add_argument('--ea_base', type=str, default='/data/code8_light',
                        help='Base directory for EA data (auto-resolves IPC-specific best_w.pt)')
    parser.add_argument('--ea_w_path', type=str, default=None,
                        help='Override: single best_w.pt path (used for ALL IPCs)')
    parser.add_argument('--ea_img_path', type=str, default=None,
                        help='Path to pre-decoded EA images.pt (skip StyleGAN decoding)')
    parser.add_argument('--baseline_dir', type=str, default=DEFAULT_BASELINE_DIR,
                        help='Directory containing distilled_data/{method}/ipc{ipc}/')
    parser.add_argument('--data_dir', type=str, default=DEFAULT_DATA_DIR,
                        help='CIFAR-10 data directory')
    parser.add_argument('--ipc', type=int, nargs='+', default=[10, 20, 30, 50],
                        help='IPC values to evaluate')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[2025, 2026])
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output', type=str, default='ood_results.json')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # OOD models (UNSEEN during EA evolution)
    ood_models = ['densenet121', 'vision_mamba']

    # Test loader
    test_transform = T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    test_set = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=False, download=True, transform=test_transform)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=4)

    # Methods to evaluate
    methods = ['random', 'dc', 'dm', 'mtt', 'ea']

    all_results = {}

    for ipc in args.ipc:
        print(f"\n{'='*70}")
        print(f"  IPC = {ipc}")
        print(f"{'='*70}")
        all_results[ipc] = {}

        for method in methods:
            print(f"\n--- Method: {method.upper()} ---")

            # Load distilled data
            if method == 'ea':
                if args.ea_img_path:
                    data = torch.load(args.ea_img_path, map_location='cpu')
                    if isinstance(data, dict):
                        images, labels = data['images'], data['labels']
                    else:
                        images = data
                        labels = torch.arange(10).repeat_interleave(ipc).long()
                elif args.ea_w_path:
                    images, labels = load_ea_data(args.ea_w_path, device)
                else:
                    # Auto-resolve best_w.pt path for this IPC
                    w_path = EA_W_PATHS.get(ipc)
                    if w_path is None:
                        # Try constructing from ea_base
                        w_path = os.path.join(args.ea_base, f'logs_ipc{ipc}', 'best_w.pt')
                    if not os.path.exists(w_path):
                        print(f"  [SKIP] EA best_w.pt not found: {w_path}")
                        all_results[ipc][method] = {m: None for m in ood_models}
                        continue
                    print(f"  Auto-resolved EA path: {w_path}")
                    images, labels = load_ea_data(w_path, device)
            elif method == 'random':
                images, labels = load_random_data(ipc, args.data_dir)
            else:
                images, labels = load_baseline_data(method, ipc, args.baseline_dir)
                if images is None:
                    print(f"  [SKIP] No data found for {method} ipc={ipc}")
                    all_results[ipc][method] = {m: None for m in ood_models}
                    continue

            print(f"  Data shape: {images.shape}")
            all_results[ipc][method] = {}

            for model_name in ood_models:
                accs = []
                for seed in args.seeds:
                    set_seed(seed)
                    acc = train_and_eval(
                        model_name, images, labels, test_loader,
                        device, steps=args.steps)
                    accs.append(acc)
                    print(f"  {model_name} seed={seed}: {acc*100:.2f}%")

                mean_acc = np.mean(accs)
                all_results[ipc][method][model_name] = round(mean_acc * 100, 2)
                print(f"  -> {model_name} mean: {mean_acc*100:.2f}%")

    # ==================== Print Results Table ====================
    print(f"\n\n{'='*70}")
    print("  OOD EVALUATION RESULTS (Unseen Architectures)")
    print(f"{'='*70}")

    for ipc in args.ipc:
        print(f"\n  IPC = {ipc}")
        header = f"  {'Method':>8}"
        for m in ood_models:
            header += f"  {m:>14}"
        header += f"  {'Mean':>8}"
        print(header)
        print("  " + "-" * (len(header) - 2))

        for method in methods:
            row = f"  {method.upper():>8}"
            vals = []
            for m in ood_models:
                v = all_results[ipc].get(method, {}).get(m, None)
                if v is not None:
                    row += f"  {v:>13.2f}%"
                    vals.append(v)
                else:
                    row += f"  {'N/A':>14}"
            if vals:
                row += f"  {np.mean(vals):>7.2f}%"
            print(row)

    # Save results
    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
