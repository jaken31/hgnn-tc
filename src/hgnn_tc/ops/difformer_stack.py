import torch

from hgnn_tc.ops.csr_spmm import _csr_spmm_raw

@torch.no_grad()
def build_summary(h, conv, block=65536):
    """Gives few results about a layer opposed to trillions of comparisons"""
    N, D = h.shape

    q_sq = torch.zeros((), device=h.device)
    k_sq = torch.zeros((), device=h.device)
    k_sum = torch.zeros(D, device=h.device)
    v_sum = torch.zeros(D, device=h.device)
    kv = torch.zeros(D, D, device=h.device)

    for start in range(0, N, block):
        rows = h[start:start + block]
        q = conv.wq(rows).float()
        k = conv.wk(rows).float()
        v = conv.wv(rows).float()

        q_sq += (q*q).sum()
        k_sq += (k*k).sum()
        k_sum += k.sum(dim=0)
        v_sum += v.sum(dim=0)
        kv += k.T @ v
    q_len = q_sq.sqrt().clamp(min=1e-6)
    k_len = k_sq.sqrt().clamp(min=1e-6)
    return q_len, kv / (N * k_len), k_sum / (N * k_len), v_sum / N

@torch.no_grad()
def global_attention(h, conv, block=65536):
    """Lets few connection nodes look at everybody for useful info"""
    q_len, kv, k_mean, v_mean = build_summary(h, conv, block)
    out = torch.empty_like(h)

    for start in range(0, h.shape[0], block):
        rows = h[start:start + block]
        q = conv.wq(rows).float() / q_len
        top = (q @ kv) + v_mean
        bottom = q @ k_mean + 1
        bottom = bottom.clamp(min=1e-6)
        out[start:start + block] = top / bottom.unsqueeze(1)
    return out

@torch.no_grad()
def neighbour_sum(h, conv, graph, block=65536):
    """Gives more useful information from neighbouring nodes"""
    crow, col, val = graph
    v = torch.empty_like(h)

    for start in range(0, h.shape[0], block):
        rows = h[start:start + block]
        v[start:start+ block] = conv.wv(rows).float()
    return _csr_spmm_raw(crow, col, val, v)

@torch.no_grad()
def layer_forward(h, conv, norm, graph, alpha=0.5, block=65536):
    """blend two layers"""
    attn = global_attention(h,conv,block)
    near = neighbour_sum(h,conv,graph,block)
    w = conv.graph_weight
    blend = (w * near) + ((1 - w) * attn)
    mixed = (alpha * blend) + ((1 - alpha) * h)
    return norm(mixed)

def _self_test():
    from hgnn_tc.models.difformer import DIFFormerConv
    from hgnn_tc.ops.csr_spmm import _make_random_sym_csr
    from hgnn_tc.models.difformer import DIFFormerS

    torch.manual_seed(0)
    h = torch.randn(1000, 256)
    conv = DIFFormerConv(256, graph_weight=0.0)   # 0 = attention only, no neighbours

    # Test 1: attention
    with torch.no_grad():
        expected = conv(h, lambda v: torch.zeros_like(v))
    got = global_attention(h, conv, block=64)
    assert torch.allclose(got, expected, atol=1e-5), "attention differs"
    print("[difformer_stack] blocked attention matches: OK")

    # Test 2: neighbour sum
    crow, col, val, A = _make_random_sym_csr(1000, 16, h.device, torch.float32)
    with torch.no_grad():
        expected = A @ conv.wv(h)
    got = neighbour_sum(h, conv, (crow, col, val), block=64)
    assert torch.allclose(got, expected, atol=1e-5), "neighbour sum differs"
    print("[difformer_stack] neighbour sum matches: OK")

    # Test 3: one full layer
    model = DIFFormerS(in_dim=128, out_dim=40, opt_level=1).eval()   # eval = dropout off
    graph = (crow, col, val)
    with torch.no_grad():
        expected = model.forward_layer(0, h, *graph, *graph)
    got = layer_forward(h, model.convs[0], model.norms[0], graph, block=64)
    assert torch.allclose(got, expected, atol=1e-5), "layer differs"
    print("[difformer_stack] full layer matches: OK")

if __name__ == "__main__":
    _self_test()
