from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv

from hgnn_tc.models.common import nvtx_range
from hgnn_tc.ops.csr_spmm import spmm_tensors


class PolynormerAttention(nn.Module):
    """Official PyG Polynormer global linear attention with sigmoid features and polynomial gating."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 1,
        beta: float = 0.9,
        qk_shared: bool = True,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.beta = beta
        self.qk_shared = qk_shared
        self.dropout = dropout

        self.h_lin = nn.Linear(dim, dim)
        self.wq = None if qk_shared else nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.ln = nn.LayerNorm(dim)
        self.lin_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, D = x.shape
        H, d = self.num_heads, self.head_dim
        inv_n = 1.0 / float(N)

        h = self.h_lin(x)
        k = torch.sigmoid(self.wk(x)).view(N, H, d)
        if self.qk_shared:
            q = k
        else:
            assert self.wq is not None
            q = torch.sigmoid(self.wq(x)).view(N, H, d)
        v = self.wv(x).view(N, H, d)

        q_h = q.transpose(0, 1)    # [H, N, d]
        k_t = k.permute(1, 2, 0)   # [H, d, N]
        v_h = v.transpose(0, 1)    # [H, N, d]

        kv = torch.bmm(k_t, v_h) * inv_n
        num = torch.bmm(q_h, kv)

        k_sum = (k_t.sum(dim=-1, keepdim=True, dtype=torch.float32) * inv_n).to(v.dtype)
        den = torch.bmm(q_h, k_sum) + 1e-6

        out = (num / den).transpose(0, 1).reshape(N, D)
        out = self.ln(out) * (h + self.beta)
        out = F.relu(self.lin_out(out))
        return F.dropout(out, p=self.dropout, training=self.training)


class Polynormer(nn.Module):
    """Official PyG Polynormer: 7 local polynomial layers (GCN or GAT) -> 2 global polynomial layers."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        opt_level: int,
        local_type: str = "gcn",
        hidden_dim: int = 256,
        num_local_layers: int = 7,
        num_global_layers: int = 2,
        num_heads: int = 1,
        beta: float = 0.9,
        in_dropout: float = 0.15,
        dropout: float = 0.5,
        global_dropout: float = 0.5,
        post_bn: bool = True,
        qk_shared: bool = True,
    ) -> None:
        super().__init__()
        assert local_type in ("gcn", "gat")
        assert hidden_dim % num_heads == 0
        self.opt_level = opt_level
        self.local_type = local_type
        self.beta = beta
        self.in_dropout = in_dropout
        self.dropout = dropout
        self.post_bn = post_bn

        head_dim = hidden_dim // num_heads
        self.h_lins = nn.ModuleList()
        self.lins = nn.ModuleList()
        self.lns = nn.ModuleList()
        self.post_bns = nn.ModuleList() if post_bn else None

        self.local_convs: nn.ModuleList | None = None
        self.local_lins: nn.ModuleList | None = None
        if local_type == "gat" or opt_level == 0:
            self.local_convs = nn.ModuleList()
        else:
            self.local_lins = nn.ModuleList()

        for i in range(num_local_layers):
            d_in = in_dim if i == 0 else hidden_dim
            self.h_lins.append(nn.Linear(d_in, hidden_dim))
            self.lins.append(nn.Linear(d_in, hidden_dim))
            self.lns.append(nn.LayerNorm(hidden_dim))
            if self.post_bns is not None:
                self.post_bns.append(nn.BatchNorm1d(hidden_dim))

            if local_type == "gat":
                assert self.local_convs is not None
                self.local_convs.append(
                    GATConv(
                        d_in,
                        head_dim,
                        heads=num_heads,
                        concat=True,
                        add_self_loops=(opt_level == 0),
                        bias=False,
                    )
                )
            elif opt_level == 0:
                assert self.local_convs is not None
                self.local_convs.append(
                    GCNConv(d_in, hidden_dim, cached=False, normalize=True)
                )
            else:
                assert self.local_lins is not None
                self.local_lins.append(nn.Linear(d_in, hidden_dim, bias=False))

        self.ln = nn.LayerNorm(hidden_dim)
        self.global_attns = nn.ModuleList(
            [
                PolynormerAttention(
                    hidden_dim,
                    num_heads=num_heads,
                    beta=beta,
                    qk_shared=qk_shared,
                    dropout=global_dropout,
                )
                for _ in range(num_global_layers)
            ]
        )
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward_local_layer(
        self, i: int, x: torch.Tensor, *graph_args: torch.Tensor 
    ) -> torch.Tensor:
        local_nvtx = "Sparse-Attn" if self.local_type == "gat" else "SpMM"
        h = F.relu(self.h_lins[i](x))
        with nvtx_range(local_nvtx):
            if self.local_type == "gat" or self.opt_level == 0:
                assert self.local_convs is not None
                msg = self.local_convs[i](x, graph_args[0])
            else:
                assert self.local_lins is not None
                crow, col, val, t_crow, t_col, t_val = graph_args
                msg = spmm_tensors(
                    crow, col, val, t_crow, t_col, t_val, self.local_lins[i](x)
                )
        
        x = msg + self.lins[i](x)
        if self.post_bns is not None:
            x = self.post_bns[i](x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return (1.0 - self.beta) * self.lns[i](h * x) + self.beta * x


    def forward(self, x: torch.Tensor, *graph_args: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.in_dropout, training=self.training)
        x_local: torch.Tensor | None = None

        for i in range(len(self.h_lins)):
            x = self.forward_local_layer(i, x, *graph_args)
            x_local = x if x_local is None else x_local + x


        assert x_local is not None
        x_global = self.ln(x_local)
        for attn in self.global_attns:
            with nvtx_range("Global-Branch"):
                x_global = attn(x_global)

        return self.out_proj(x_global)
    
    def microbench_spec(
        self,
        graph_args: tuple[torch.Tensor, ...],
        num_nodes: int,
        device: torch.device,
        model_dtype: torch.dtype,
    ) -> dict:
        if self.local_type != "gcn" or self.opt_level == 0:
            raise NotImplementedError("microbench requires polynormer_gcn at opt_level >= 1")
        assert self.local_lins is not None
        i = 1 if len(self.h_lins) > 1 else 0
        crow, col, val, t_crow, t_col, t_val = graph_args
        h_lin, local_lin, lin = self.h_lins[i], self.local_lins[i], self.lins[i]
        return {
            "layer_name": "PolynormerLocalGCNLayer",
            "num_layers": len(self.h_lins),
            "hidden_dim": h_lin.in_features,
            "spmm_width": local_lin.out_features,
            "layer_fn": lambda x: self.forward_local_layer(i, x, *graph_args),
            "spmm_fn": lambda v: spmm_tensors(crow, col, val, t_crow, t_col, t_val, v),
            "proj_fn": lambda x: (h_lin(x), local_lin(x), lin(x)),
        }
