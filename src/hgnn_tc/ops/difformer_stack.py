import torch

def build_summary(h, conv, block=65536):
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
        v = conv.wk(rows).float()

        q_sq += (q*q).sum()
        k_sq += (k*k).sum()
        k_sum += k.sum(dim=0)
        v_sum += v.sum(dim=0)
        kv += a.T @ b
    return q_len, kv / (N * k_len), k_sum / (N * k_len), v_sum / N
