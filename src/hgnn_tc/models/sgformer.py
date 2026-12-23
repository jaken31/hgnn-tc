from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from hgnn_tc.models.common import nvtx_range
from hgnn_tc.ops.csr_spmm import spmm_tensors

class SGFormerAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 1, global_norm: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.global_norm = global_norm

        self.wq = nn.Linear(dim, num_heads * dim)
        self.wk = nn.Linear(dim, num_heads * dim)
        self.wv = nn.Linear(dim, num_heads * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        H, D = self.num_heads, self.dim
        inv_n = 1.0 / float(N)

        v = self.wv(x).view(N, H, D)
        q = self.wq(x).view(N, H, D)
        k = self.wk(x).view(N, H, D)

        if self.global_norm:
            q = q / torch.linalg.vector_norm(q, dtype=torch.float32).clamp(min=1e-6).to(v.dtype)
            k = k / torch.linalg.vector_norm(k, dtype=torch.float32).clamp(min=1e-6).to(v.dtype)
        else:
            q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(v.dtype)
            k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(v.dtype)

        q_h = q.transpose(0, 1)
        k_t = k.permute(1, 2, 0)
        v_h = v.transpose(0, 1)

        #Numerator
        kv = torch.bmm(k_t, v_h) * inv_n
        num = torch.bmm(q_h, kv) + v_h

        k_mean = (k_t.sum(dim=-1, keepdim=True, dtype=torch.float32) * inv_n).to(v.dtype)
        den = (torch.bmm(q_h, k_mean) + 1.0).clamp(min=1e-6)

        return (num / den).transpose(0, 1).mean(dim=1)


class SGFormer(nn.Module):
    """SGFormer: 3 layer GCN in parallel with 1 layer global linear attention"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        opt_level: int,
        hidden_dim: int = 256,
        num_local_layers: int = 3,
        num_heads: int = 1,
        graph_weight: float = 0.5,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.opt_level = opt_level
        self.graph_weight = graph_weight
        self.dropout = dropout

        self.gcn_in_proj = nn.Linear(in_dim, hidden_dim)
        self.gcn_in_bn = nn.BatchNorm1d(hidden_dim)

        if opt_level == 0:
            self.gcn_layers = nn.ModuleList(
                [GCNConv(hidden_dim, hidden_dim, cached=False, add_self_loops=True) for _ in range(num_local_layers)]
            )
            self.gcn_lins = None
        else:
            self.gcn_layers = None
            self.gcn_lins = nn.ModuleList(
                [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_local_layers)]
            )
        self.gcn_bns = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_local_layers)])

        self.global_in_proj = nn.Linear(in_dim, hidden_dim)
        self.global_in_norm = nn.LayerNorm(hidden_dim)
        self.global_attn = SGFormerAttention(hidden_dim, num_heads)
        self.global_norm = nn.LayerNorm(hidden_dim)

        self.out_proj = nn.Linear(hidden_dim, out_dim)
    def forward_gcn_layer(
        self,
        i: int,
        h_local: torch.Tensor,
        last_x: torch.Tensor,
        *graph_args: torch.Tensor,
    ) -> torch.Tensor:
        with nvtx_range("SpMM"):
            if self.opt_level == 0:
                assert self.gcn_layers is not None
                out = self.gcn_layers[i](h_local, graph_args[0])
            else:
                assert self.gcn_lins is not None
                crow, col, val, t_crow, t_col, t_val = graph_args
                out = spmm_tensors(
                    crow, col, val, t_crow, t_col, t_val, self.gcn_lins[i](h_local)
                )
        out = self.gcn_bns[i](out)
        out = F.relu(out)
        out = F.dropout(out, p=self.dropout, training=self.training)
        return out + last_x

    def forward(self, x: torch.Tensor, *graph_args: torch.Tensor) -> torch.Tensor:
        h_local = self.gcn_in_proj(x)
        h_local = self.gcn_in_bn(h_local)
        h_local = F.relu(h_local)
        h_local = F.dropout(h_local, p=self.dropout, training=self.training)
        last_x = h_local 

        for i in range(len(self.gcn_bns)):
            h_local = self.forward_gcn_layer(i, h_local, last_x, *graph_args)

        with nvtx_range("Global-Branch"):
            h_global = self.global_in_proj(x)
            h_global = self.global_in_norm(h_global)
            h_global = F.relu(h_global)
            h_global = F.dropout(h_global, p=self.dropout, training=self.training)
            h_global_prev = h_global

            h_global = self.global_attn(h_global)
            h_global = (h_global + h_global_prev) * 0.5
            h_global = self.global_norm(h_global)
            h_global = F.relu(h_global)
            h_global = F.dropout(h_global, p=self.dropout, training=self.training)

        h = self.graph_weight * h_local + (1.0 - self.graph_weight) * h_global
        return self.out_proj(h)
    def microbench_spec(
        self,
        graph_args: tuple[torch.Tensor, ...],
        num_nodes: int,
        device: torch.device,
        model_dtype: torch.dtype,
    ) -> dict:
        if self.opt_level == 0:
            raise NotImplementedError("microbench requires opt_level >= 1 (CSR SpMM)")
        assert self.gcn_lins is not None
        crow, col, val, t_crow, t_col, t_val = graph_args
        lin = self.gcn_lins[0]
        last_x = torch.randn(num_nodes, lin.in_features, device=device, dtype=model_dtype)
        return {
            "layer_name": "SGFormerGCNLayer",
            "num_layers": len(self.gcn_bns),
            "hidden_dim": lin.in_features,
            "spmm_width": lin.out_features,
            "layer_fn": lambda h: self.forward_gcn_layer(0, h, last_x, *graph_args),
            "spmm_fn": lambda v: spmm_tensors(crow, col, val, t_crow, t_col, t_val, v),
            "proj_fn": lambda h: lin(h),
        }
