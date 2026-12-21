from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

@contextmanager
def nvtx_range(name:str, enabled: bool = True):
    active = enabled and torch.cuda.is_available() and not torch.compiler.is_compiling()

    if active: 
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if active: torch.cuda.nvtx.range_pop()


class GlobalLinearAttention(nn.Module):
    """Shared L2 norm linear global attention (DIFFormer-s / SGFormer / Polynormer)."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:    
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.wq = nn.Linear(dim, dim)
        self.wk = nn.Linear(dim, dim)
        self.wv = nn.Linear(dim, dim)
        self.wo = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, D = x.shape
        H, d = self.num_heads, self.head_dim
        inv_n = 1.0 / float(N)

        v = self.wv(x).view(N, H, d)
        q = F.normalize(self.wq(x).view(N, H, d), p=2, dim=-1).to(v.dtype)
        k = F.normalize(self.wk(x).view(N, H, d), p=2, dim=-1).to(v.dtype)
        

        q_h = q.transpose(0, 1)
        k_t = k.permute(1, 2, 0)
        v_h = v.transpose(0, 1)

        kv = torch.bmm(k_t, v_h) * inv_n
        num = torch.bmm(q_h, kv) + v_h * inv_n

        k_sum = k_t.sum(dim=-1, keepdim=True, dtype=v.dtype) * inv_n
        den = (torch.bmm(q_h, k_sum) + 1.0).clamp(min=1e-6)

        out = (num / den).transpose(0, 1).reshape(N, D)
        return self.wo(out)

class SparseGraphAttention(nn.Module):
    """Unmodified PyTorch 3S sparse multi head attention """

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.wq = nn.Linear(dim, dim)
        self.wk = nn.Linear(dim, dim)
        self.wv = nn.Linear(dim, dim)
        self.wo = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N, D = x.shape
        H, d = self.num_heads, self.head_dim
        src, dst = edge_index[0], edge_index[1]

        q = self.wq(x).view(N, H, d)
        k = self.wk(x).view(N, H, d)
        v = self.wv(x).view(N, H, d)

        scores = (q[dst] * k[src]).sum(dim=-1) * self.scale

        s = scores.float()
        dst_h = dst.unsqueeze(-1).expand(-1, H)
        with torch.no_grad():
            max_s = torch.full((N, H), -1e9, device=x.device, dtype=torch.float32)
            max_s.scatter_reduce_(0, dst_h, s, reduce="amax", include_self=False)
        exp_s = torch.exp(s - max_s[dst])
        sum_s = torch.zeros((N, H), device=x.device, dtype=torch.float32)
        sum_s.scatter_add_(0, dst_h, exp_s)
        alpha = (exp_s / sum_s[dst].clamp(min=1e-6)).to(v.dtype)

        msg = v[src] * alpha.unsqueeze(-1)
        out = torch.zeros((N, H, d), device=x.device, dtype=v.dtype)
        out.index_add_(0, dst, msg)

        return self.wo(out.reshape(N, D))
