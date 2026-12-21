from __future__ import annotations

import torch
import torch.nn as nn

from hgnn_tc.models.common import SparseGraphAttention, nvtx_range

class _ExphormerBlock(nn.Module):
    def __init__(
            self, dim: int, num_heads: int = 4, ffn_mult: int = 4
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SparseGraphAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Linear(dim * ffn_mult, dim),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        with nvtx_range("Sparse-Attn"):
            h = h + self.attn(self.norm1(h), edge_index)
        with nvtx_range("Global-Branch"):
            h = h + self.ffn(self.norm2(h))
        return h

class Exphormer(nn.Module):
    """Exphormer: 4 sparse attention blocks over local + expander + 4 virtual nodes."""

    def __init__(
        self,
        in_dim: int, 
        out_dim: int, 
        opt_level: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        num_virtual: int = 4,
    ) -> None:
        super().__init__()
        self.opt_level = opt_level
        self.num_virtual = num_virtual

        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.virtual_emb = nn.Parameter(torch.randn(num_virtual, hidden_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [_ExphormerBlock(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, *graph_args: torch.Tensor) -> torch.Tensor:
        edge_index = graph_args[0]
        num_real = x.shape[0]

        h_real = self.in_proj(x)
        v_emb = self.virtual_emb.to(dtype=h_real.dtype)
        h = torch.cat([h_real, v_emb], dim=0)

        for block in self.blocks:
            h = block(h, edge_index)

        return self.out_proj(self.out_norm(h[:num_real]))
