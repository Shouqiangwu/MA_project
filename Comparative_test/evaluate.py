"""
Unified evaluation script for distilled datasets.
Loads distilled data from DC/DM/MTT, trains 4 models, outputs 3 tables (one per method).
"""
import os, sys, argparse, json
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import torchvision, torchvision.transforms as T
from models import build_eval_model, set_seed, CIFAR10_MEAN, CIFAR10_STD


def get_test_loader(data_dir='../data', batch_size=256):
    transform = T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    test_set = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)
    return DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)


def train_and_eval(model_name, train_images, train_labels, test_loader,
                   device, steps=1000, lr=0.01, batch_size=128):
    """Train a model on distilled data (images in [0,1]) and return test accuracy."""
    net = build_eval_model(model_name).to(device)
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

    # Load images to GPU
    imgs = train_images.to(device)
    lbls = train_labels.to(device)
    n = imgs.shape[0]

    for step in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), device=device)
        x = imgs[idx]
        y = lbls[idx]

        # Augment then normalize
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


def evaluate_method(method, ipcs, model_names, test_loader, device,
                    data_dir='../data', seeds=(42, 142, 242), steps=1000):
    """Evaluate one method across all IPCs and models. Returns dict[ipc][model] = mean_acc."""
    results = {}
    for ipc in ipcs:
        path_img = f"distilled_data/{method}/ipc{ipc}/images.pt"
        path_lbl = f"distilled_data/{method}/ipc{ipc}/labels.pt"
        if not os.path.exists(path_img):
            print(f"  [SKIP] {path_img} not found")
            results[ipc] = {m: None for m in model_names}
            continue

        images = torch.load(path_img, weights_only=True)
        labels = torch.load(path_lbl, weights_only=True)
        print(f"\n  [{method.upper()}] IPC={ipc}, data shape={images.shape}")

        results[ipc] = {}
        for mname in model_names:
            accs = []
            for seed in seeds:
                set_seed(seed)
                acc = train_and_eval(mname, images, labels, test_loader, device, steps=steps)
                accs.append(acc)
                print(f"    {mname} seed={seed}: {acc:.4f}")
            mean_acc = np.mean(accs)
            std_acc = np.std(accs)
            results[ipc][mname] = mean_acc
            print(f"    -> {mname} avg: {mean_acc:.4f} ± {std_acc:.4f}")

    return results


def print_table(method, results, model_names, ipcs):
    """Print a formatted 4x4 table for one method."""
    print(f"\n{'='*70}")
    print(f"  Method: {method.upper()}")
    print(f"{'='*70}")

    # Header
    header = f"{'IPC':>6}"
    for m in model_names:
        header += f"  {m:>14}"
    print(header)
    print("-" * len(header))

    # Rows
    for ipc in ipcs:
        row = f"{ipc:>6}"
        for m in model_names:
            val = results.get(ipc, {}).get(m, None)
            if val is not None:
                row += f"  {val*100:>13.2f}%"
            else:
                row += f"  {'N/A':>14}"
        print(row)
    print()


def save_results_json(all_results, model_names, ipcs, path='results.json'):
    """Save all results to JSON for later use."""
    out = {}
    for method, results in all_results.items():
        out[method] = {}
        for ipc in ipcs:
            out[method][str(ipc)] = {}
            for m in model_names:
                val = results.get(ipc, {}).get(m, None)
                out[method][str(ipc)][m] = round(val * 100, 2) if val else None
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Results saved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', type=str, nargs='+', default=['dc', 'dm', 'mtt'])
    parser.add_argument('--ipcs', type=int, nargs='+', default=[10, 20, 30, 50])
    parser.add_argument('--models', type=str, nargs='+',
                        default=['resnet18', 'vit_tiny', 'mobilenet_v2', 'convnet'])
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--data_dir', type=str, default='../data')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    test_loader = get_test_loader(args.data_dir)
    all_results = {}

    for method in args.methods:
        print(f"\n{'#'*70}")
        print(f"# Evaluating: {method.upper()}")
        print(f"{'#'*70}")
        all_results[method] = evaluate_method(
            method, args.ipcs, args.models, test_loader, args.device,
            data_dir=args.data_dir, steps=args.steps)

    # Print all 3 tables
    print("\n\n" + "=" * 70)
    print("  FINAL RESULTS")
    print("=" * 70)
    for method in args.methods:
        print_table(method, all_results[method], args.models, args.ipcs)

    # Save to JSON
    save_results_json(all_results, args.models, args.ipcs)
