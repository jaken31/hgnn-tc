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

@torch.no_grad()
def norm_forward(mixed, norm):
    """returning parts we save for going back, makes it easier to do the backward calc"""
    mixed = mixed.float()
    average = mixed.mean(dim=1, keepdim=True)
    centred = mixed - average
    spread = ((centred * centred).mean(dim=1, keepdim=True) + norm.eps).sqrt()
    x_hat = centred / spread
    return x_hat, spread

@torch.no_grad()
def norm_backward(g, x_hat, spread, norm):
    """use x_hat and spread (saved) to do layernorm going backward"""
    g = g.float()
    a = g * norm.weight
    shift = a.mean(dim=1, keepdim=True)
    stretch = (a * x_hat).mean(dim=1, keepdim=True)
    grad_mixed = ((a - shift) - stretch * x_hat) / spread
    grad_weight = (g * x_hat).sum(dim=0)
    grad_bias = g.sum(dim=0)
    return grad_mixed, grad_weight, grad_bias

@torch.no_grad()
def mix_backward(grad_mixed, w, alpha):
    """share gradient between attention, neighbours and old h"""
    grad_blend = alpha * grad_mixed
    grad_h = (1 - alpha) * grad_mixed
    grad_near = w * grad_blend
    grad_attn = (1 - w) * grad_blend
    return grad_attn, grad_near, grad_h

@torch.no_grad()
def near_backward(grad_near, graph):
    """send nthe neighbour gradient back to values"""
    crow, col, val = graph
    return _csr_spmm_raw(crow, col, val, grad_near)

@torch.no_grad()
def divide_backward(grad_attn, top, bottom):
    """send attention gradient back to top and bottom"""
    grad_top = grad_attn / bottom.unsqueeze(1)
    grad_bottom = (-(grad_top * top).sum(dim=1) / bottom)
    return grad_top, grad_bottom

@torch.no_grad()
def summary_backward(h,conv,grad_attn,q_len,kv,k_mean,v_mean,block=65536):
    """add up every node's gradient to summary"""
    grad_kv = torch.zeros_like(kv)
    grad_k_mean = torch.zeros_like(k_mean)
    grad_v_mean = torch.zeros_like(v_mean)

    for start in range(0, h.shape[0], block):
        rows = h[start:start + block]
        q = conv.wq(rows).float() / q_len
        top = (q @ kv) + v_mean
        bottom = q @ k_mean + 1
        grad_top, grad_bottom = divide_backward(grad_attn[start:start + block], top, bottom)

        grad_v_mean += grad_top.sum(dim=0) 
        grad_kv += q.T @ grad_top
        grad_k_mean += q.T @ grad_bottom
    return grad_kv, grad_k_mean, grad_v_mean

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

    # Test 4: our LayerNorm
    norm = model.norms[0]
    mixed = torch.randn(1000, 256)      # random numbers, just for this test
    x_hat, spread = norm_forward(mixed, norm)
    with torch.no_grad():
        expected = norm(mixed)
        got = x_hat * norm.weight + norm.bias
    assert torch.allclose(got, expected, atol=1e-5), "norm differs"
    print("[difformer_stack] LayerNorm matches: OK")

    # Test 5: LayerNorm going backward
    z = mixed.clone().requires_grad_(True)
    g = torch.randn(1000, 256)          # random numbers, just for this test
    norm(z).backward(g)                 # PyTorch's own answer
    grad_mixed, grad_weight, grad_bias = norm_backward(g, x_hat, spread, norm)
    assert torch.allclose(grad_mixed, z.grad, atol=1e-4), "mixed gradient differs"
    assert torch.allclose(grad_weight, norm.weight.grad, atol=1e-4), "weight gradient differs"
    assert torch.allclose(grad_bias, norm.bias.grad, atol=1e-4), "bias gradient differs"
    print("[difformer_stack] LayerNorm backward matches: OK")

    # Test 6: sharing out the gradient
    w, alpha = 0.8, 0.7      # 0.7 on purpose, so alpha and 1 - alpha differ
    attn, near, old_h = (torch.randn(1000, 256, requires_grad=True) for _ in range(3))
    (alpha * (w * near + (1 - w) * attn) + (1 - alpha) * old_h).backward(g)
    grad_attn, grad_near, grad_h = mix_backward(g, w, alpha)
    assert torch.allclose(grad_attn, attn.grad, atol=1e-5), "attn gradient differs"
    assert torch.allclose(grad_near, near.grad, atol=1e-5), "near gradient differs"
    assert torch.allclose(grad_h, old_h.grad, atol=1e-5), "h gradient differs"
    print("[difformer_stack] mix backward matches: OK")

    # Test 7: neighbour sum going backward
    v = torch.randn(1000, 256, requires_grad=True)
    (A @ v).backward(grad_near)
    assert torch.allclose(near_backward(grad_near, graph), v.grad, atol=1e-5), "V gradient differs"
    print("[difformer_stack] neighbour sum backward matches: OK")

    # Test 8: undoing the division
    top = torch.randn(1000, 256, requires_grad=True)               # random numbers
    bottom = (torch.rand(1000) + 0.5).requires_grad_(True)         # random, from 0.5 to 1.5
    (top / bottom.unsqueeze(1)).backward(g)
    grad_top, grad_bottom = divide_backward(g, top, bottom)
    assert torch.allclose(grad_top, top.grad, atol=1e-4), "top gradient differs"
    assert torch.allclose(grad_bottom, bottom.grad, atol=1e-4), "bottom gradient differs"
    print("[difformer_stack] divide backward matches: OK")

    # Test 9: gradients for the summary
    q_len, kv, k_mean, v_mean = build_summary(h, conv, block=64)
    for t in (kv, k_mean, v_mean):
        t.requires_grad_(True)
    q = (conv.wq(h) / q_len).detach()
    ((q @ kv + v_mean) / (q @ k_mean + 1).unsqueeze(1)).backward(g)
    grad_kv, grad_k_mean, grad_v_mean = summary_backward(h, conv, g, q_len, kv, k_mean, v_mean, block=64)
    assert torch.allclose(grad_kv, kv.grad, atol=1e-4), "kv gradient differs"
    assert torch.allclose(grad_k_mean, k_mean.grad, atol=1e-4), "k_mean gradient differs"
    assert torch.allclose(grad_v_mean, v_mean.grad, atol=1e-4), "v_mean gradient differs"
    print("[difformer_stack] summary backward matches: OK")

if __name__ == "__main__":
    _self_test()
