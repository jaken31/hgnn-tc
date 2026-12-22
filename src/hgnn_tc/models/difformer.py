from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from hgnn_tc.models.common import nvtx_range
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

class DIFFormerConv(nn.Module):
    def __init__(self, dim:int, num_heads: int = 1, graph_weight: float = 0.8) -> None:
        super().__init__()
        self.dim = dim 
        self.num_heads = num_heads
        self.graph_weight = graph_weight

        self.wq = nn.Linear(dim, num_heads * dim)
        self.wk = nn.Linear(dim, num_heads * dim)
        self.wv = nn.Linear(dim, num_heads * dim)

    def forward(
        self,
        h: torch.Tensor,
        local_fn,
    ) -> torch.Tensor:
        N = h.shape[0]
        H, D = self.num_heads, self.dim
        inv_n = 1.0 / float(N)

        v_flat = self.wv(h)
        v = v_flat.view(N, H, D)
        q = self.wq(h).view(N, H, D)
        k = self.wk(h).view(N, H, D)

        with nvtx_range("Global-Branch"):
            q = (q / torch.linalg.vector_norm(q.float()).clamp(min=1e-6)).to(v.dtype)
            k = (k / torch.linalg.vector_norm(k.float()).clamp(min=1e-6)).to(v.dtype)

            q_h = q.transpose(0, 1)
            k_t = k.permute(1, 2, 0)
            v_h = v.transpose(0, 1)

            # Numerator: (1/N) Q(K^T V) + (1/N) sum_j V_j
            kv = torch.bmm(k_t, v_h) * inv_n
            v_mean = v_h.sum(dim=1, keepdim=True, dtype=torch.float32).to(v.dtype) * inv_n
            num = torch.bmm(q_h, kv) + v_mean

            # Denominator: (1/N) Q(K^T 1) + 1
            k_mean = k_t.sum(dim=-1, keepdim=True, dtype=torch.float32).to(v.dtype) * inv_n
            den = (torch.bmm(q_h, k_mean) + 1.0).clamp(min=1e-6)
            attn_out = (num / den).transpose(0, 1)

        # Local graph diffusion on the SAME projected V
        with nvtx_range("SpMM"):
            gcn_out = local_fn(v_flat).view(N, H, D)

        #Combine branches and average heads
        out = (1.0 - self.graph_weight) * attn_out + self.graph_weight * gcn_out
        return out.mean(dim=1)

class DIFFormerS(nn.Module):
    """DIFFormer-s: 4 layers of parallel GlobalLinearAttention and local SpMM"""

    def __init__(
        self, 
        in_dim: int,
        out_dim: int,
        opt_level: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 1,
        alpha: float = 0.5,
        graph_weight: float = 0.8,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.opt_level = opt_level
        self.alpha = alpha
        self.dropout = dropout

        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)

        self.convs = nn.ModuleList(
            [DIFFormerConv(hidden_dim, num_heads, graph_weight=graph_weight) for _ in range(num_layers)]
        )
        self.local_prop = _PyGNormProp() if opt_level == 0 else None
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, *graph_args: torch.Tensor) -> torch.Tensor:
        if self.opt_level == 0:
            local_prop = self.local_prop
            assert local_prop is not None
            edge_index = graph_args[0]
            local_fn = lambda v: local_prop(v, edge_index)
        else: 
            crow, col, val, t_crow, t_col, t_val = graph_args
            local_fn = lambda v: spmm_tensors(crow, col, val, t_crow, t_col, t_val, v)

        h = F.relu(self.in_norm(self.in_proj(x)))
        h = F.dropout(h, p=self.dropout, training=self.training)

        for conv, norm in zip(self.convs, self.norms):
            h_prev = h
            h = conv(h, local_fn)
            h = self.alpha * h + (1.0 - self.alpha) * h_prev
            h = norm(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        
        return self.out_proj(h)

