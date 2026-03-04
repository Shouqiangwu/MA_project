"""
Pure-PyTorch Vision Mamba for 32x32 CIFAR-10.
No external dependencies (no mamba-ssm needed).

Architecture:
  32x32 image -> 4x4 patches (64 patches) -> linear embed -> N x MambaBlocks -> cls head

Each MambaBlock implements the selective state space model (S6) using standard PyTorch ops.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SelectiveSSM(nn.Module):
    """Selective State Space Model (S6) — core of Mamba, pure PyTorch."""
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)

        # Input projection: x -> (z, x_proj)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # 1D depthwise conv on the x branch
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=self.d_inner, bias=True
        )

        # SSM parameters: B, C, delta are input-dependent (selective)
        self.x_proj = nn.Linear(self.d_inner, self.d_state * 2 + 1, bias=False)  # B, C, dt
        # A is NOT input-dependent — log-spaced initialization
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))  # (d_inner, d_state)
        self.D = nn.Parameter(torch.ones(self.d_inner))  # skip connection

        # dt (delta) projection
        self.dt_proj = nn.Linear(1, self.d_inner, bias=True)
        # Initialize dt bias to small positive values for stable training
        with torch.no_grad():
            self.dt_proj.bias.uniform_(0.001, 0.1)

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        """x: (B, L, d_model) -> (B, L, d_model)"""
        B, L, _ = x.shape

        # Input projection -> z (gate) and x_ssm
        xz = self.in_proj(x)  # (B, L, 2*d_inner)
        x_ssm, z = xz.chunk(2, dim=-1)  # each (B, L, d_inner)

        # 1D conv (causal)
        x_ssm = x_ssm.transpose(1, 2)  # (B, d_inner, L)
        x_ssm = self.conv1d(x_ssm)[:, :, :L]  # causal: trim to original length
        x_ssm = x_ssm.transpose(1, 2)  # (B, L, d_inner)
        x_ssm = F.silu(x_ssm)

        # Compute selective SSM parameters from input
        x_param = self.x_proj(x_ssm)  # (B, L, d_state*2 + 1)
        B_sel = x_param[:, :, :self.d_state]  # (B, L, d_state)
        C_sel = x_param[:, :, self.d_state:self.d_state*2]  # (B, L, d_state)
        dt_raw = x_param[:, :, -1:]  # (B, L, 1)

        # Delta (discretization step) — softplus for positivity
        dt = F.softplus(self.dt_proj(dt_raw))  # (B, L, d_inner)

        # Discretize: A_bar = exp(A * dt), B_bar = B * dt
        A = -torch.exp(self.A_log)  # (d_inner, d_state), negative for stability
        # (B, L, d_inner, 1) * (1, 1, d_inner, d_state) -> (B, L, d_inner, d_state)
        A_bar = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        B_bar = dt.unsqueeze(-1) * B_sel.unsqueeze(2)  # (B, L, d_inner, d_state)

        # Sequential scan (the core SSM recurrence)
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            h = A_bar[:, t] * h + B_bar[:, t] * x_ssm[:, t].unsqueeze(-1)
            y_t = (h * C_sel[:, t].unsqueeze(1)).sum(dim=-1)  # (B, d_inner)
            ys.append(y_t)
        y = torch.stack(ys, dim=1)  # (B, L, d_inner)

        # Skip connection with D
        y = y + x_ssm * self.D.unsqueeze(0).unsqueeze(0)

        # Gate with z
        y = y * F.silu(z)

        # Output projection
        return self.out_proj(y)


class MambaBlock(nn.Module):
    """Residual Mamba block: LayerNorm -> SelectiveSSM -> residual."""
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSM(d_model, d_state, d_conv, expand)

    def forward(self, x):
        return x + self.ssm(self.norm(x))


class VisionMamba(nn.Module):
    """
    Vision Mamba for CIFAR-10 (32x32).

    Patches the image into 4x4 patches (8x8 grid = 64 patches),
    processes bidirectionally through Mamba blocks, classifies via mean pooling.
    """
    def __init__(self, image_size=32, patch_size=4, num_classes=10,
                 d_model=192, depth=6, d_state=16, d_conv=4, expand=2):
        super().__init__()
        assert image_size % patch_size == 0
        self.patch_size = patch_size
        num_patches = (image_size // patch_size) ** 2  # 64
        patch_dim = 3 * patch_size * patch_size  # 48

        # Patch embedding
        self.patch_embed = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, d_model),
            nn.LayerNorm(d_model),
        )
        # Learnable positional embedding
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)

        # Forward Mamba blocks
        self.blocks_fwd = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand) for _ in range(depth)
        ])
        # Backward Mamba blocks (bidirectional)
        self.blocks_bwd = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand) for _ in range(depth)
        ])

        # Classification head
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, img):
        B = img.shape[0]
        p = self.patch_size
        # Patchify: (B, 3, 32, 32) -> (B, 64, 48)
        x = img.unfold(2, p, p).unfold(3, p, p)  # (B, 3, 8, 8, 4, 4)
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous()  # (B, 8, 8, 3, 4, 4)
        x = x.view(B, -1, 3 * p * p)  # (B, 64, 48)

        # Embed + positional
        x = self.patch_embed(x) + self.pos_embed

        # Forward direction
        x_fwd = x
        for blk in self.blocks_fwd:
            x_fwd = blk(x_fwd)

        # Backward direction (flip sequence, process, flip back)
        x_bwd = x.flip(1)
        for blk in self.blocks_bwd:
            x_bwd = blk(x_bwd)
        x_bwd = x_bwd.flip(1)

        # Merge forward + backward
        x = (x_fwd + x_bwd) / 2.0

        # Mean pooling -> classify
        x = self.norm(x.mean(dim=1))
        return self.head(x)


def vision_mamba_small(num_classes=10):
    """Small Vision Mamba for CIFAR-10: ~2.8M params, 6 layers."""
    return VisionMamba(
        image_size=32, patch_size=4, num_classes=num_classes,
        d_model=192, depth=6, d_state=16, d_conv=4, expand=2
    )
