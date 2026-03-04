"""
Random Baseline Evaluation
Randomly sample IPC images per class from CIFAR-10, then evaluate on 3 models.
Uses EXACTLY the same evaluation pipeline as DC/DM/MTT and EA.
"""
import os, argparse, json, random, time
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.models import resnet18, mobilenet_v2


# ==================== Seed ====================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================== Models (identical to train_baselines.py in code8) ====================
class MiniViT(nn.Module):
    def __init__(self, image_size=32, patch_size=4, num_classes=10, dim=192,
                 depth=9, heads=12, mlp_dim=768, dropout=0.1, emb_dropout=0.1):
        super().__init__()
        num_patches = (image_size // patch_size) ** 2
        patch_dim = 3 * patch_size ** 2
        self.patch_size = patch_size
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.patch_to_embedding = nn.Sequential(
            nn.LayerNorm(patch_dim), nn.Linear(patch_dim, dim), nn.LayerNorm(dim))
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=heads,
                dim_feedforward=mlp_dim, dropout=dropout,
                activation='gelu', batch_first=True),
            num_layers=depth)
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

    def forward(self, img):
        p = self.patch_size
        x = img.unfold(2, p, p).unfold(3, p, p)
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous().view(img.shape[0], -1, p*p*3)
        x = self.patch_to_embedding(x)
        b, n, _ = x.shape
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = x + self.pos_embedding[:, :n+1]
        x = self.dropout(x)
        x = self.transformer(x)
        return self.mlp_head(x[:, 0])


def build_model(name, num_classes=10):
    name = name.lower()
    if 'resnet18' in name:
        net = resnet18(weights=None)
        net.fc = nn.Linear(512, num_classes)
        return net
    if 'mobilenet' in name:
        net = mobilenet_v2(weights=None)
        net.classifier[1] = nn.Linear(1280, num_classes)
        return net
    if 'vit' in name:
        return MiniViT(num_classes=num_classes)
    raise ValueError(f"Unknown model: {name}")


# ==================== Constants (same as EA) ====================
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)


# ==================== Sample random subset ====================
def sample_random_subset(data_dir, ipc, sample_seed=0):
    """Randomly sample IPC images per class from CIFAR-10 train set. Returns [0,1] tensors."""
    dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=T.ToTensor())

    targets = np.array(dataset.targets)
    rng = np.random.RandomState(sample_seed)

    images, labels = [], []
    for c in range(10):
        class_idx = np.where(targets == c)[0]
        chosen = rng.choice(class_idx, ipc, replace=False)
        for i in chosen:
            img, _ = dataset[i]
            images.append(img)
            labels.append(c)

    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


# ==================== Train & Eval (same protocol as DC/DM/MTT evaluate.py) ====================
def train_and_eval(model_name, train_images, train_labels, test_loader,
                   device, steps=1000, lr=0.01, batch_size=128):
    net = build_model(model_name).to(device)
    net.train()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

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
        x, y = imgs[idx], lbls[idx]

        with torch.no_grad():
            x = aug(x)
            x = (x - mean_t) / std_t

        optimizer.zero_grad()
        criterion(net(x), y).backward()
        optimizer.step()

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
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ipcs', type=int, nargs='+', default=[10, 20, 30, 50])
    parser.add_argument('--models', type=str, nargs='+',
                        default=['resnet18', 'vit_tiny', 'mobilenet_v2'])
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    test_transform = T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    test_set = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=False, download=True, transform=test_transform)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=4)

    seeds = (2025, 2026)
    results = {}

    for ipc in args.ipcs:
        print(f"\n{'='*60}")
        print(f"  Random Baseline: IPC={ipc}")
        print(f"{'='*60}")

        # Sample a fixed random subset (use ipc as part of seed for different subsets)
        images, labels = sample_random_subset(args.data_dir, ipc, sample_seed=42)
        print(f"  Data shape: {images.shape}")

        results[ipc] = {}
        for mname in args.models:
            accs = []
            for seed in seeds:
                set_seed(seed)
                acc = train_and_eval(mname, images, labels, test_loader,
                                     args.device, steps=args.steps)
                accs.append(acc)
                print(f"    {mname} seed={seed}: {acc:.4f}")
            mean_acc = np.mean(accs)
            results[ipc][mname] = mean_acc
            print(f"    -> {mname} avg: {mean_acc:.4f}")

    # Print table
    print(f"\n{'='*60}")
    print(f"  RANDOM BASELINE RESULTS")
    print(f"{'='*60}")
    header = f"{'IPC':>6}"
    for m in args.models:
        header += f"  {m:>14}"
    print(header)
    print("-" * len(header))
    for ipc in args.ipcs:
        row = f"{ipc:>6}"
        for m in args.models:
            val = results[ipc].get(m, None)
            row += f"  {val*100:>13.2f}%" if val else f"  {'N/A':>14}"
        print(row)

    # Save JSON
    out = {}
    for ipc in args.ipcs:
        out[str(ipc)] = {m: round(results[ipc][m]*100, 2) for m in args.models}
    with open('random_results.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to random_results.json")
