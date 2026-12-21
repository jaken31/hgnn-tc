from __future__ import annotations

import torch

@torch.library.custom_op("hgnn_tc::csr_spmm_raw", mutates_args=())

def _csr_spmm_raw(
        crow: torch.Tensor,
        col: torch.Tensor,
        val: torch.Tensor,
        x: torch.Tensor,
) -> torch.Tensor:
    num_rows = crow.shape[0] - 1
    num_cols = x.shape[0]

    with torch.sparse.check_sparse_tensor_invariants(False):
        A = torch.sparse_csr_tensor(crow, col, val, size=(num_rows, num_cols))
    return torch.sparse.mm(A, x.contiguous())

@_csr_spmm_raw.register_fake
def _(
        crow: torch.Tensor,
        col: torch.Tensor,
        val: torch.Tensor,
        x: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((crow.shape[0] - 1, x.shape[1]))

@torch.library.custom_op("hgnn_tc::csr_spmm", mutates_args=())
def csr_spmm_tensors(
        crow: torch.Tensor,
        col: torch.Tensor,
        val: torch.Tensor,
        t_crow: torch.Tensor,
        t_col: torch.Tensor,
        t_val: torch.Tensor,
        x: torch.Tensor,
) -> torch.Tensor:
    return _csr_spmm_raw(crow, col, val, x)

@csr_spmm_tensors.register_fake
def _(
    crow: torch.Tensor,
    col: torch.Tensor,
    val: torch.Tensor,
    t_crow: torch.Tensor,
    t_col: torch.Tensor,
    t_val: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((crow.shape[0] - 1, x.shape[1]))

def _setup_context(ctx, inputs, output) -> None:
    _, _, _, t_crow, t_col, t_val, _ = inputs
    ctx.save_for_backward(t_crow, t_col, t_val)


def _backward(ctx, grad_out: torch.Tensor):
    t_crow, t_col, t_val = ctx.saved_tensors
    # Align grad_out to A_T's dtype (never cast A_T); Inductor fuses this cast upstream
    if grad_out.dtype != t_val.dtype:
        grad_out = grad_out.to(t_val.dtype)
    grad_x = _csr_spmm_raw(t_crow, t_col, t_val, grad_out)
    return None, None, None, None, None, None, grad_x


csr_spmm_tensors.register_autograd(_backward, setup_context=_setup_context)

def spmm_tensors(
        crow: torch.Tensor,
        col: torch.Tensor,
        val: torch.Tensor,
        t_crow: torch.Tensor,
        t_col: torch.Tensor,
        t_val: torch.Tensor,
        x: torch.Tensor,
) -> torch.Tensor:
    if x.dtype != val.dtype:
        x = x.to(val.dtype)
    return csr_spmm_tensors(crow, col, val, t_crow, t_col, t_val, x)

def spmm(A_csr: torch.Tensor, A_T_csr: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return spmm_tensors(
        A_csr.crow_indices(),
        A_csr.col_indices(),
        A_csr.values(),
        A_T_csr.crow_indices(),
        A_T_csr.col_indices(),
        A_T_csr.values(),
        x
    )

def _make_random_sym_csr(n: int, avg_deg: int, device: torch.device, dtype: torch.dtype):
    g = torch.Generator().manual_seed(0)
    num_edges = n * avg_deg
    src = torch.randint(0, n, (num_edges,), generator=g)
    dst = torch.randint(0, n, (num_edges,), generator=g)
    # Symmetrize & build normalized dense reference + int32 CSR
    row = torch.cat([src, dst])
    col = torch.cat([dst, src])
    key = row * n + col
    key = torch.unique(key)
    row, col = key // n, key % n

    deg = torch.bincount(row, minlength=n).float().clamp(min=1.0)
    val = deg[row].pow(-0.5) * deg[col].pow(-0.5)

    counts = torch.bincount(row, minlength=n)
    crow = torch.empty(n + 1, dtype=torch.int32)
    crow[0] = 0
    crow[1:] = torch.cumsum(counts, dim=0, dtype=torch.int32)
    col_i32 = col.to(torch.int32)

    A_dense = torch.zeros((n, n), dtype=torch.float32)
    A_dense[row, col] = val
    return (
        crow.to(device),
        col_i32.to(device),
        val.to(device=device, dtype=dtype),
        A_dense.to(device=device, dtype=dtype),
    )


def _self_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtypes = [torch.float32, torch.bfloat16] if device.type == "cuda" else [torch.float32]

    for dt in dtypes:
        crow, col, val, A_dense = _make_random_sym_csr(512, 16, device, dt)
        x_ref = torch.randn(512, 256, device=device, dtype=dt, requires_grad=True)
        x_op = x_ref.detach().clone().requires_grad_(True)
        grad_out = torch.randn(512, 256, device=device, dtype=dt)

        y_ref = A_dense @ x_ref
        y_ref.backward(grad_out)

        y_op = spmm_tensors(crow, col, val, crow, col, val, x_op)
        y_op.backward(grad_out)

        tol = 1e-2 if dt == torch.bfloat16 else 1e-4
        assert torch.allclose(y_op, y_ref, atol=tol, rtol=tol), f"Fwd mismatch ({dt})"
        assert torch.allclose(x_op.grad, x_ref.grad, atol=tol, rtol=tol), f"Bwd mismatch ({dt})"
        print(f"[csr_spmm] {device} {dt} fwd+bwd parity: OK")

    # Verify torch.compile (0 graph breaks) on a mini GNN block
    if device.type == "cuda":
        crow, col, val, _ = _make_random_sym_csr(512, 16, device, torch.bfloat16)
        block = torch.nn.Sequential(
            torch.nn.LayerNorm(256),
            torch.nn.Linear(256, 256),
        ).to(device)

        def step(x, crow, col, val):
            h = block(x)
            h = spmm_tensors(crow, col, val, crow, col, val, h)
            return torch.nn.functional.gelu(h + x)

        compiled = torch.compile(step, mode="max-autotune", fullgraph=True)
        x = torch.randn(512, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = compiled(x, crow, col, val)
            out.sum().backward()
        assert x.grad is not None and x.grad.isfinite().all()
        print("[csr_spmm] torch.compile(mode='max-autotune', fullgraph=True) BF16: OK (0 graph breaks)")


if __name__ == "__main__":
    _self_test()
