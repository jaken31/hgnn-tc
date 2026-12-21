from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from hgnn_tc.models.common import GlobalLinearAttention, nvtx_range
from hgnn_tc.ops.csr_spmm import spmm_tensors

class SGFormer(nn.Module):
    """SGFormer: 3 layer GCN in parallel with 1 layer global linear attention"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        opt_level: int,
        hidden_dim: int = 256,
        num_local_layers: int = 3,
        num_heads: int = 4,
        alpha: float = 0.5,
    ) -> None:
        super().__init__()
        self.opt_level = opt_level
        self.alpha = alpha

        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)

        if opt_level == 0:
            self.gcn_layers = nn.ModuleList(
                [GCNConv(hidden_dim, hidden_dim, cached=False, add_self_loops=True) for _ in range(num_local_layers)]
            )
            self.gcn_lins = None
        else:
            self.gcn_layers = None
            self.gcn_lins = nn.ModuleList(
                [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_local_layers)]
            )
        self.gcn_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_local_layers)])

        self.global_attn = GlobalLinearAttention(hidden_dim, num_heads)
        self.global_norm = nn.LayerNorm(hidden_dim)

        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, *graph_args: torch.Tensor) -> torch.Tensor:
        h0 = F.relu(self.in_norm(self.in_proj(x)))

        h_local = h0
        for i, norm in enumerate(self.gcn_norms):
            with nvtx_range("SpMM"):
                if self.opt_level == 0:
                    assert self.gcn_layers is not None
                    h_next = self.gcn_layers[i](h_local, graph_args[0])
                else:
                    assert self.gcn_lins is not None
                    crow, col, val, t_crow, t_col, t_val = graph_args
                    h_next = spmm_tensors(crow, col, val, t_crow, t_col, t_val, self.gcn_lins[i](h_local))
            h_local = F.relu(norm(h_next + h_local))

        with nvtx_range("Global-Branch"):
            h_global = F.relu(self.global_norm(self.global_attn(h0) + h0))

        h = self.alpha * h_global + (1.0 - self.alpha) * h_local
        return self.out_proj(h)

