import sys
import os
import torch
import torch.nn as nn
import numpy as np
import argparse
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import torchvision.models as models # 引入 torchvision 以防万一

# ================= 1. 内置 Mini-ViT (32x32适配版) =================
class MiniViT(nn.Module):
    def __init__(self, image_size=32, patch_size=4, num_classes=10, dim=192, depth=9, heads=12, mlp_dim=768,
                 dropout=0.1, emb_dropout=0.1):
        super().__init__()
        assert image_size % patch_size == 0, 'Image dimensions must be divisible by the patch size.'
        num_patches = (image_size // patch_size) ** 2
        patch_dim = 3 * patch_size ** 2

        self.patch_size = patch_size
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.patch_to_embedding = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim, dropout=dropout,
                                       activation='gelu', batch_first=True),
            num_layers=depth
        )

        self.to_cls_token = nn.Identity()

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, img):
        p = self.patch_size
        x = img.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).contiguous().view(img.shape[0], -1, p * p * 3)
        x = self.patch_to_embedding(x)
        b, n, _ = x.shape
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)
        x = self.transformer(x)
        x = self.to_cls_token(x[:, 0])
        return self.mlp_head(x)

# ================= 2. 【新增】内置 SimpleConvNet (3层卷积) =================
# 这是一个经典的 CIFAR-10 Baseline 网络
class SimpleConvNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # 32 -> 16
            
            # Layer 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # 16 -> 8
            
            # Layer 3
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # 8 -> 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ================= 3. 路径导航 =================
current_dir = os.path.dirname(os.path.abspath(__file__))
stylegan_dir = os.path.join(current_dir, 'stylegan2-ada-pytorch')
if stylegan_dir not in sys.path: sys.path.append(stylegan_dir)
if current_dir not in sys.path: sys.path.append(current_dir)

try:
    import dnnlib
    import legacy
    from train_baselines import build_model as baseline_build_model
    from train_baselines import accuracy, set_seed
except ImportError:
    print("⚠️ 警告: 无法导入 train_baselines，使用内置备选方案...")
    def accuracy(output, target, topk=(1,)):
        # 简单的 accuracy 实现
        if hasattr(output, 'topk'): # 如果是 Logits
             _, pred = output.topk(1, 1, True, True)
             pred = pred.t()
             correct = pred.eq(target.view(1, -1).expand_as(pred))
             return correct[:1].view(-1).float().sum(0, keepdim=True).mul_(100.0 / target.size(0)).item()
        else: # 如果是模型对象
             # 这里无法简单模拟 train_baselines.accuracy 的完整逻辑，
             # 但下面 train_one_model 里我们手动算 accuracy
             pass

    def set_seed(seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        np.random.seed(seed)

    def baseline_build_model(name, num_classes):
        raise ImportError(f"找不到 train_baselines")


# ================= 4. Dataset 定义 =================
class AugmentedTensorDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label


# ================= 5. 模型构建 (核心逻辑) =================
def get_model(name, device):
    name = name.lower()
    
    # --- 1. ViT ---
    if 'vit' in name:
        return MiniViT().to(device)
    
    # --- 2. ConvNet (新增逻辑) ---
    if 'convnet' in name or 'cnn' in name:
        print(f"👉 Building Local SimpleConvNet for {name}")
        return SimpleConvNet().to(device)

    # --- 3. 尝试从 train_baselines 导入 ---
    try:
        return baseline_build_model(name, num_classes=10).to(device)
    except:
        # --- 4. 备用方案 (Torchvision) ---
        print(f"⚠️ Warning: Building {name} from torchvision...")
        if 'resnet18' in name:
            net = models.resnet18(pretrained=False)
            net.fc = nn.Linear(512, 10)
        elif 'mobilenet' in name:
            net = models.mobilenet_v2(pretrained=False)
            net.classifier[1] = nn.Linear(1280, 10)
        else:
            raise ValueError(f"无法构建模型 {name}")
        return net.to(device)


# ================= 6. 数据生成 =================
def generate_raw_data(w_path, device):
    print(f"Loading Best W from {w_path}...")
    network_pkl = "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/cifar10.pkl"
    with dnnlib.util.open_url(network_pkl) as f:
        G = legacy.load_network_pkl(f)['G_ema'].to(device)

    data = torch.load(w_path, map_location=device)
    if isinstance(data, dict) and 'w' in data:
        ws, labels = data['w'], data['labels']
    elif hasattr(data, 'w'):
        ws, labels = data.w, data.labels
    else:
        # 兼容旧格式
        ws = data
        ipc = ws.shape[0] // 10
        labels = torch.tensor([i // ipc for i in range(ws.shape[0])]).long().to(device)

    print(f"✅ Loaded W shape: {ws.shape}")

    with torch.no_grad():
        imgs = G.synthesis(ws.to(device), noise_mode='const', force_fp32=True)
        imgs = (imgs + 1) * 0.5
        imgs = torch.clamp(imgs, 0, 1)

    del G
    torch.cuda.empty_cache()
    return imgs.detach().cpu(), labels.cpu()


def train_one_model(model_name, train_loader, test_loader, device, steps, lr):
    net = get_model(model_name, device)
    net.train()

    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    iterator = iter(train_loader)
    for _ in range(steps):
        try:
            inputs, targets = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            inputs, targets = next(iterator)

        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

    # Evaluation
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    return correct / total


# ================= 7. 主程序 =================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--w_path', type=str, default='best_w.pt')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=128)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 生成数据
    if not os.path.exists(args.w_path):
        print(f"❌ Error: 找不到文件 {args.w_path}")
        return

    train_imgs, train_labels = generate_raw_data(args.w_path, device)

    # 2. 定义增强
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # 3. 封装 Dataset
    train_ds = AugmentedTensorDataset(train_imgs, train_labels, transform=train_transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)

    test_set = datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=2)

    # 4. 测试模型列表 (包含 convnet)
    model_list = ['convnet', 'resnet18', 'vit_tiny', 'mobilenet_v2']

    print(f"\n======== ⚔️ Final Evaluation with Augmentation (Steps={args.steps}) ⚔️ ========")
    print(f"Models to test: {model_list}")

    for m in model_list:
        print(f"\nTesting Model: {m} ...")
        accs = []
        for i in range(3): # 跑3次取平均
            set_seed(i * 100 + 42)
            try:
                acc = train_one_model(m, train_loader, test_loader, device, args.steps, lr=0.01)
                accs.append(acc)
                print(f"  Run {i + 1}: {acc:.2%}")
            except Exception as e:
                print(f"  Run {i + 1} Failed: {e}")

        if accs:
            avg_acc = np.mean(accs)
            std_acc = np.std(accs)
            print(f"  👉 {m} Average: {avg_acc:.2%} ± {std_acc:.2%}")

    print("\n" + "=" * 50)
    print("Done! Check your results above.")


if __name__ == "__main__":
    main()