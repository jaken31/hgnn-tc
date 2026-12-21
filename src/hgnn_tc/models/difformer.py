from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from hgnn_tc.models.common import GlobalLinearAttention, nvtx_range
from hgnn_tc.ops.csr_spmm import spmm_tensors

class _PyGNormProp(MessagePassing):
    """Weightless norm graph diffusion matching the official DIFFormer-s"""

    def __init__(self) -> None:
        super().__init__(aggr="add")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        ei, ew = gcn_norm(edge_index, num_nodes=x.shape[0], add_self_loops=True, dtype=x.dtype)
        return self.propagate(ei, x=x, norm=ew)
    
    def message(self, x_j: torch.Tensor, norm: torch.Tensor | None = None) -> torch.Tensor:
        assert norm is not None
        return norm.view(-1, 1) * x_j

class DIFFormerS(nn.Module):
    """DIFFormer-s: 4 layers of parallel GlobalLinearAttention and local SpMM"""

    def __init__(
        self, 
        in_dim: int,
        out_dim: int,
        opt_level: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        alpha: float = 0.5,
    ) -> None:
        super().__init__()
        self.opt_level = opt_level
        self.alpha = alpha

        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)

        self.global_layers = nn.ModuleList(
            [GlobalLinearAttention(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.local_prop = _PyGNormProp() if opt_level == 0 else None
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, *graph_args: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.in_norm(self.in_proj(x)))

        for g_attn, norm in zip(self.global_layers, self.norms):
            with nvtx_range("Global-Branch"):
                h_global = g_attn(h)

            with nvtx_range("SpMM"):
                if self.opt_level == 0:
                    assert self.local_prop is not None
                    h_local = self.local_prop(h, graph_args[0])
                else:
                    crow, col, val, t_crow, t_col, t_val = graph_args
                    h_local = spmm_tensors(crow, col, val, t_crow, t_col, t_val, h)

            h = self.alpha * h + (1.0 - self.alpha) * 0.5 * (h_global + h_local)
            h = F.relu(norm(h))

        return self.out_proj(h)
