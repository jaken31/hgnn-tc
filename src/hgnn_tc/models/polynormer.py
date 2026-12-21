from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv

from hgnn_tc.models.common import GlobalLinearAttention, nvtx_range
from hgnn_tc.ops.csr_spmm import spmm_tensors

class Polynormer(nn.Module):
    """Polynormer: 4 gated local layer (GCN or GAT) -> 2 global polynomial layers."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        opt_level: int,
        local_type: str = "gcn",
        hidden_dim: int = 256,
        num_local_layers: int = 4,
        num_global_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        assert local_type in ("gcn", "gat")
        assert hidden_dim % num_heads == 0
        self.opt_level = opt_level
        self.local_type = local_type

        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)

        # 4 local layers: either GCN or GAT + learned beta gating
        self.local_convs: nn.ModuleList | None = None
        self.local_lins: nn.ModuleList | None = None
        if local_type == "gat":
            head_dim = hidden_dim // num_heads
            self.local_convs = nn.ModuleList(
                [
                    GATConv(
                        hidden_dim,
                        head_dim,
                        heads=num_heads,
                        concat=True,
                        add_self_loops=(opt_level == 0),
                    )
                    for _ in range(num_local_layers)
                ]
            )
        elif opt_level == 0:
            self.local_convs = nn.ModuleList(
                [
                    GCNConv(
                        hidden_dim,
                        hidden_dim,
                        cached=False,
                        add_self_loops=True
                    )
                    for _ in range(num_local_layers)
                ]
            )
        else: 
            self.local_lins = nn.ModuleList(
                [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_local_layers)]
            )

        self.local_betas = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_local_layers)])
        self.local_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_local_layers)])

        self.global_attns = nn.ModuleList(
            [GlobalLinearAttention(hidden_dim, num_heads) for _ in range(num_global_layers)]
        )
        self.global_gates = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_global_layers)])
        self.global_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_global_layers)])

        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, *graph_args: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.in_norm(self.in_proj(x)))

        local_nvtx = "Sparse-Attn" if self.local_type == "gat" else "SpMM"
        for i, (beta_lin, norm) in enumerate(zip(self.local_betas, self.local_norms)):
            with nvtx_range(local_nvtx):
                if self.local_type == "gat" or self.opt_level == 0:
                    assert self.local_convs is not None
                    h_msg = self.local_convs[i](h, graph_args[0])
                else:
                    assert self.local_lins is not None
                    crow, col, val, t_crow, t_col, t_val = graph_args
                    h_msg = spmm_tensors(
                        crow, col, val, t_crow, t_col, t_val, self.local_lins[i](h)
                    )

            beta = torch.sigmoid(beta_lin(h))
            h = F.relu(norm(beta * h + (1.0 - beta) * h_msg))

        for g_attn, g_gate, norm in zip(self.global_attns, self.global_gates, self.global_norms):
            with nvtx_range("Global-Branch"):
                h_attn = g_attn(h)
                gate = torch.sigmoid(g_gate(h))
                h = norm(h + gate * h_attn)
        
        return self.out_proj(h)
