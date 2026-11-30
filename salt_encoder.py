"""SALT / V-JEPA style video ViT (3D RoPE) used as a per-frame image encoder for LeWM.

The ViT mirrors the p-salt ``VisionTransformer`` (``use_rope=True``) so the
``encoder`` state dict of a p-salt student checkpoint loads 1:1. Each frame is
encoded alone: a tubelet-2 patch embedding is collapsed by summing its kernel
over time, which is exactly what the tubelet-2 model computes on a clip made of
the same frame twice.

``SaltEncoder`` exposes the interface ``jepa.JEPA`` expects from its encoder:
``encoder(pixels, interpolate_pos_encoding=True).last_hidden_state`` where token
0 is the frame-level embedding. SALT has no CLS token, so token 0 is the mean of
the patch tokens; the patch tokens follow at ``[:, 1:]``.
"""
from functools import partial
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

# name -> (embed_dim, depth, num_heads)
SALT_ARCHS = {
    "salt_vit_small_rope": (384, 12, 6),
    "salt_vit_base_rope": (768, 12, 12),
    "salt_vit_large_rope": (1024, 24, 16),
}
_STRIP_PREFIXES = ("module.", "backbone.")


class RoPEAttention3D(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        # p-salt layout: three even-width contiguous slices (frame | row | column),
        # leftover channels unrotated. 20 per axis for head_dim 64.
        self.axis_dim = 2 * ((head_dim // 3) // 2)
        omega = 1.0 / 10000 ** (torch.arange(self.axis_dim // 2).float() / (self.axis_dim / 2.0))
        self.register_buffer("omega", omega, persistent=False)

    def rotate(self, x, pos):
        a = self.axis_dim
        sin, cos = [], []
        for p in pos:  # frame, row, column
            f = p[:, None].float() * self.omega[None]  # [N, a/2]
            sin += [f.sin(), f.sin()]  # tiled [v, v], as in p-salt
            cos += [f.cos(), f.cos()]
        sin, cos = torch.cat(sin, -1), torch.cat(cos, -1)  # [N, 3a]
        xr = x[..., : 3 * a].float()
        rot = torch.stack((-xr[..., 1::2], xr[..., 0::2]), dim=-1).flatten(-2)
        return torch.cat(((xr * cos + rot * sin).to(x.dtype), x[..., 3 * a :]), dim=-1)

    def forward(self, x, pos):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        x = F.scaled_dot_product_attention(self.rotate(q, pos), self.rotate(k, pos), v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, norm_layer):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = RoPEAttention3D(dim, num_heads)
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x, pos):
        x = x + self.attn(self.norm1(x), pos)
        return x + self.mlp(self.norm2(x))


class PatchEmbed3D(nn.Module):
    def __init__(self, patch_size, embed_dim):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.proj = nn.Conv3d(
            3, embed_dim, kernel_size=(1, patch_size, patch_size), stride=(1, patch_size, patch_size)
        )

    def forward(self, x):
        # [B, 3, H, W] -> one-frame clip [B, 3, 1, H, W] -> [B, N, C]
        return self.proj(x.unsqueeze(2)).flatten(2).transpose(1, 2)


class SaltViT(nn.Module):
    def __init__(self, embed_dim=384, depth=12, num_heads=6, patch_size=16, mlp_ratio=4.0):
        super().__init__()
        self.embed_dim = embed_dim
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.patch_embed = PatchEmbed3D(patch_size, embed_dim)
        self.blocks = nn.ModuleList(
            [Block(embed_dim, num_heads, mlp_ratio, norm_layer) for _ in range(depth)]
        )
        self.norm = norm_layer(embed_dim)

    def forward(self, x):
        """[B, 3, H, W] -> normed patch tokens [B, H/p * W/p, C]."""
        p = self.patch_embed.patch_size[0]
        h, w = x.shape[-2] // p, x.shape[-1] // p
        rows, cols = torch.meshgrid(
            torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij"
        )
        rows, cols = rows.flatten(), cols.flatten()
        pos = (torch.zeros_like(rows), rows, cols)  # (frame, row, column) of every token
        x = self.patch_embed(x)
        for blk in self.blocks:
            x = blk(x, pos)
        return self.norm(x)


def load_salt_state_dict(path, key="encoder"):
    """Encoder state dict of a p-salt checkpoint, with a per-frame patch embedding."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if key not in ckpt:
        raise KeyError(f"'{key}' not in checkpoint {path}; top-level keys: {list(ckpt.keys())}")
    state_dict = {}
    for k, v in ckpt[key].items():
        for prefix in _STRIP_PREFIXES:
            if k.startswith(prefix):
                k = k[len(prefix) :]
        state_dict[k] = v
    w = state_dict["patch_embed.proj.weight"]  # [C, 3, tubelet, p, p]
    if w.shape[2] > 1:
        state_dict["patch_embed.proj.weight"] = w.sum(dim=2, keepdim=True)
    return state_dict


class SaltEncoder(nn.Module):
    """SALT ViT as the LeWM encoder. ``freeze=True`` keeps it fixed (no finetuning)."""

    def __init__(self, arch="salt_vit_small_rope", checkpoint=None, key="encoder", freeze=True):
        super().__init__()
        embed_dim, depth, num_heads = SALT_ARCHS[arch]
        self.vit = SaltViT(embed_dim=embed_dim, depth=depth, num_heads=num_heads)
        self.freeze = freeze

        # checkpoint=None: random init, or weights restored later by load_state_dict
        if checkpoint is not None:
            missing, unexpected = self.vit.load_state_dict(
                load_salt_state_dict(checkpoint, key), strict=False
            )
            if missing:
                raise RuntimeError(f"{checkpoint} does not match '{arch}'. Missing keys: {missing}")
            if unexpected:
                print(f"[salt] ignoring unexpected keys in {checkpoint}: {unexpected}")
            print(f"[salt] loaded {arch} from {checkpoint} (key={key}, freeze={freeze})")

        if freeze:
            self.vit.requires_grad_(False)
            self.vit.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.vit.eval()
        return self

    def forward(self, pixels, interpolate_pos_encoding=True):
        with torch.set_grad_enabled(not self.freeze and torch.is_grad_enabled()):
            tokens = self.vit(pixels)  # [B, N, C]
        pooled = tokens.mean(dim=1, keepdim=True)
        return SimpleNamespace(last_hidden_state=torch.cat([pooled, tokens], dim=1))
