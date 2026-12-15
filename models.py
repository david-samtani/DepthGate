"""Vision Transformer components.

PatchEmbedding, Attention, MLP, TransformerBlock and VisionTransformer. A single
VisionTransformer class covers every variant through configuration:
independent blocks (standard), one reused block (recurrent), one reused block with
per-iteration depth embeddings (depth_embed), and one reused block with
per-iteration neuron gates (gated). Two controls for gating: one gate vector shared
by all iterations (gated_shared), and per-iteration additive pre-activation biases
on the same hidden neurons (hidden_bias).

Input-dependent gating: a small network inside the MLP computes each token's gates
from the MLP input. In the reused block it is shared by all iterations
(gated_dynamic); with independent blocks every layer has its own (standard_dynamic).
recurrent_wider is the parameter-matched control, with a wider MLP instead.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DYNAMIC_GATE_RANK, ExperimentConfig

INIT_STD = 0.02


def trunc_normal_(t: torch.Tensor) -> None:
    nn.init.trunc_normal_(t, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD)


class PatchEmbedding(nn.Module):
    """(B, C, H, W) -> (B, num_patches, embed_dim).

    A Conv2d with kernel_size = stride = patch_size is exactly "cut the image into
    non-overlapping patches, flatten each one, apply one shared linear projection".
    """

    def __init__(self, in_channels: int, patch_size: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                     # (B, D, H/P, W/P)
        return x.flatten(2).transpose(1, 2)  # (B, N, D)


class Attention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, D // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)           # each (B, heads, N, head_dim)
        x = F.scaled_dot_product_attention(q, k, v)    # (B, heads, N, head_dim)
        return self.proj(x.transpose(1, 2).reshape(B, N, D))


class MLP(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, gate_rank: int = 0):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.gate_down = self.gate_up = None
        if gate_rank:
            # nn.Linear draws its default init from the global RNG. Forking keeps every
            # other weight identical to the same seed's model without gates.
            with torch.random.fork_rng(devices=[]):
                self.gate_down = nn.Linear(embed_dim, gate_rank)
                self.gate_up = nn.Linear(gate_rank, hidden_dim)

    def forward(
        self, x: torch.Tensor, gate: torch.Tensor | None = None, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.fc1(x)          # (B, N, hidden)
        if bias is not None:
            # Before the GELU on purpose: after it, W2 (h + b) = W2 h + W2 b collapses to
            # a D-dimensional output shift instead of a per-neuron modulation.
            h = h + bias         # bias: (hidden,), broadcast over batch and tokens
        h = F.gelu(h)
        if self.gate_up is not None:
            h = h * (2 * torch.sigmoid(self.gate_up(self.gate_down(x))))  # (B, N, hidden), per token
        if gate is not None:
            h = h * gate         # gate: (hidden,), broadcast over batch and tokens
        return self.fc2(h)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm block: x + Attention(LN(x)), then + MLP(LN(.))."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int, gate_rank: int = 0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = Attention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_dim, gate_rank)

    def forward(
        self, x: torch.Tensor, gate: torch.Tensor | None = None, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x), gate, bias)


class VisionTransformer(nn.Module):
    def __init__(self, cfg: ExperimentConfig):
        super().__init__()
        D = cfg.embed_dim
        self.depth = cfg.depth
        self.share_weights = cfg.share_weights

        self.patch_embed = PatchEmbedding(cfg.in_channels, cfg.patch_size, D)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.seq_len, D))

        n_blocks = 1 if cfg.share_weights else cfg.depth
        gate_rank = DYNAMIC_GATE_RANK if cfg.use_dynamic_gates else 0
        self.blocks = nn.ModuleList(
            TransformerBlock(D, cfg.num_heads, cfg.mlp_hidden_dim, gate_rank) for _ in range(n_blocks)
        )

        # Per-iteration parameters live here, outside the shared block, so they are
        # not shared. Zero init makes every variant start identical to `recurrent`.
        self.depth_embed = nn.Parameter(torch.zeros(cfg.depth, D)) if cfg.use_depth_embed else None
        self.gate_logits = (
            nn.Parameter(torch.zeros(cfg.num_gate_vectors, cfg.mlp_dim)) if cfg.use_gates else None
        )
        self.hidden_bias = nn.Parameter(torch.zeros(cfg.depth, cfg.mlp_dim)) if cfg.use_hidden_bias else None

        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, cfg.num_classes)
        self._init_weights(cfg.seed)

    def _init_weights(self, seed: int) -> None:
        mlps = [b.mlp for b in self.blocks if b.mlp.gate_up is not None]
        gate_layers = {layer for mlp in mlps for layer in (mlp.gate_down, mlp.gate_up)}
        trunc_normal_(self.cls_token)
        trunc_normal_(self.pos_embed)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)) and m not in gate_layers:
                trunc_normal_(m.weight)
                nn.init.zeros_(m.bias)
        # A separate RNG stream, so the draws above match the model without gates. The
        # zero up-projection makes every gate exactly 1 at init, like the static gates.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for mlp in mlps:
                trunc_normal_(mlp.gate_down.weight)
                nn.init.zeros_(mlp.gate_down.bias)
                nn.init.zeros_(mlp.gate_up.weight)
                nn.init.zeros_(mlp.gate_up.bias)

    def gates(self) -> torch.Tensor | None:
        """Effective gate values g_t = 2 * sigmoid(a_t), shape (depth, mlp_dim), range (0, 2).

        A single shared gate vector is repeated across iterations.
        """
        if self.gate_logits is None:
            return None
        return (2 * torch.sigmoid(self.gate_logits)).expand(self.depth, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)                                # (B, 64, D)
        cls = self.cls_token.expand(x.shape[0], -1, -1)        # (B, 1, D)
        x = torch.cat([cls, x], dim=1) + self.pos_embed        # (B, 65, D)

        gates = self.gates()
        for t in range(self.depth):
            block = self.blocks[0 if self.share_weights else t]
            if self.depth_embed is not None:
                x = x + self.depth_embed[t]                    # (D,) broadcast over batch and tokens
            x = block(
                x,
                gate=None if gates is None else gates[t],
                bias=None if self.hidden_bias is None else self.hidden_bias[t],
            )

        return self.head(self.norm(x[:, 0]))                   # (B, num_classes)

    def no_weight_decay(self) -> set[str]:
        """Names of parameters excluded from weight decay: biases, LayerNorm, embeddings, gates."""
        excluded = {"cls_token", "pos_embed", "depth_embed", "gate_logits", "hidden_bias"}
        return {name for name, p in self.named_parameters() if p.ndim <= 1 or name in excluded}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
