"""
Shared model definitions for comparative experiments.
- ConvNetBN: standard 3-layer ConvNet for DC/DM/MTT distillation inner loop
- 4 evaluation models: ResNet18, MiniViT, MobileNetV2, SimpleConvNet
- DSA (Differentiable Siamese Augmentation)
"""
import random, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, mobilenet_v2


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================== Distillation inner-loop model ====================
class ConvNetBN(nn.Module):
    """Standard 3-layer ConvNet (DC/DM/MTT papers)."""
    def __init__(self, channel=3, num_classes=10, net_width=128, net_depth=3):
        super().__init__()
        features = []
        in_ch = channel
        for _ in range(net_depth):
            features += [
                nn.Conv2d(in_ch, net_width, 3, padding=1),
                nn.InstanceNorm2d(net_width, affine=True),
                nn.ReLU(inplace=True),
                nn.AvgPool2d(2),
            ]
            in_ch = net_width
        self.features = nn.Sequential(*features)
        self.classifier = nn.Linear(net_width * 4 * 4, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def embed(self, x):
        x = self.features(x)
        return x.view(x.size(0), -1)


# ==================== Evaluation models ====================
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


class SimpleConvNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64*4*4, 512), nn.ReLU(), nn.Linear(512, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_eval_model(name, num_classes=10):
    name = name.lower()
    if 'vit' in name:
        return MiniViT(num_classes=num_classes)
    if name in ('convnet', 'cnn', 'simpleconvnet'):
        return SimpleConvNet(num_classes=num_classes)
    if 'resnet18' in name:
        net = resnet18(weights=None)
        net.fc = nn.Linear(512, num_classes)
        return net
    if 'mobilenet' in name:
        net = mobilenet_v2(weights=None)
        net.classifier[1] = nn.Linear(1280, num_classes)
        return net
    raise ValueError(f"Unknown model: {name}")


# ==================== DSA (Differentiable Siamese Augmentation) ====================
def dsa_augment(images, seed=None):
    """Simplified DSA: crop + flip + color jitter (all differentiable)."""
    if seed is not None:
        state = torch.random.get_rng_state()
        torch.manual_seed(seed)

    # Random crop with padding=4
    images = F.pad(images, [4]*4, mode='reflect')
    oh = torch.randint(0, 8, (1,)).item()
    ow = torch.randint(0, 8, (1,)).item()
    images = images[:, :, oh:oh+32, ow:ow+32]

    # Random horizontal flip
    if torch.rand(1).item() > 0.5:
        images = images.flip(-1)

    # Brightness jitter
    factor = 1.0 + (torch.rand(1, device=images.device) - 0.5) * 0.4
    images = images * factor.view(1, 1, 1, 1)

    if seed is not None:
        torch.random.set_rng_state(state)
    return images


# ==================== Data loading ====================
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)


def load_cifar10_by_class(data_dir, normalize=True):
    """Load CIFAR-10 train set grouped by class. Returns dict[int, Tensor[N,3,32,32]]."""
    import torchvision, torchvision.transforms as T
    tfs = [T.ToTensor()]
    if normalize:
        tfs.append(T.Normalize(CIFAR10_MEAN, CIFAR10_STD))
    dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=T.Compose(tfs))
    class_images = {c: [] for c in range(10)}
    for img, label in dataset:
        class_images[label].append(img)
    for c in range(10):
        class_images[c] = torch.stack(class_images[c])
    return class_images


def init_syn_from_real(class_images, ipc, device):
    """Initialize synthetic images by sampling from real data."""
    syn_images, syn_labels = [], []
    for c in range(10):
        idx = torch.randperm(len(class_images[c]))[:ipc]
        syn_images.append(class_images[c][idx].clone())
        syn_labels.append(torch.full((ipc,), c, dtype=torch.long))
    syn_images = torch.cat(syn_images).to(device).requires_grad_(True)
    syn_labels = torch.cat(syn_labels).to(device)
    return syn_images, syn_labels


def denormalize(images):
    """Convert from normalized space back to [0,1]."""
    mean = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1).to(images.device)
    std = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1).to(images.device)
    return (images * std + mean).clamp(0, 1)
