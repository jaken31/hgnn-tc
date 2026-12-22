from __future__ import annotations

import torch
import torch.nn as nn

from hgnn_tc.data.graphs import GraphBundle, repr_kind_for
from hgnn_tc.models.difformer import DIFFormerS
from hgnn_tc.models.exphormer import Exphormer
from hgnn_tc.models.polynormer import Polynormer
from hgnn_tc.models.sgformer import SGFormer

MODEL_NAMES = (
    "difformer_s",
    "sgformer",
    "polynormer_gcn",
    "polynormer_gat",
    "exphormer",
)


def build_model(
    name: str,
    in_dim: int,
    out_dim: int,
    opt_level: int,
    hidden_dim: int = 256,
    num_heads: int | None = None,
    num_virtual: int = 4,
) -> nn.Module:
    if name == "difformer_s":
        heads = 1 if num_heads is None else num_heads
        return DIFFormerS(in_dim, out_dim, opt_level, hidden_dim=hidden_dim, num_layers=4, num_heads=heads)
    if name == "sgformer":
        heads = 1 if num_heads is None else num_heads
        return SGFormer(in_dim, out_dim, opt_level, hidden_dim=hidden_dim, num_local_layers=3, num_heads=heads)
    if name == "polynormer_gcn":
        heads = 1 if num_heads is None else num_heads
        return Polynormer(in_dim, out_dim, opt_level, local_type="gcn", hidden_dim=hidden_dim, num_heads=heads)
    if name == "polynormer_gat":
        heads = 1 if num_heads is None else num_heads
        return Polynormer(in_dim, out_dim, opt_level, local_type="gat", hidden_dim=hidden_dim, num_heads=heads)
    if name == "exphormer":
        heads = 4 if num_heads is None else num_heads
        return Exphormer(
            in_dim, out_dim, opt_level, hidden_dim=hidden_dim, num_layers=4, num_heads=heads, num_virtual=num_virtual
        )
    raise ValueError(f"Unknown model '{name}'. Expected one of {MODEL_NAMES}.")


def extract_graph_args(bundle: GraphBundle, model_name: str, opt_level: int) -> tuple[torch.Tensor, ...]:
    """Unpack plain dense graph tensors from GraphBundle so torch.compile never sees sparse_csr."""
    kind = repr_kind_for(model_name, opt_level)
    if kind == "csr":
        if bundle.csr_tensors is not None and bundle.csr_T_tensors is not None:
            return (*bundle.csr_tensors, *bundle.csr_T_tensors)
        assert bundle.A_csr is not None and bundle.A_T_csr is not None
        return (
            bundle.A_csr.crow_indices().clone(),
            bundle.A_csr.col_indices().clone(),
            bundle.A_csr.values().clone(),
            bundle.A_T_csr.crow_indices().clone(),
            bundle.A_T_csr.col_indices().clone(),
            bundle.A_T_csr.values().clone(),
        )
    if kind == "coo":
        assert bundle.edge_index is not None
        return (bundle.edge_index,)
    if kind == "coo_sorted":
        assert bundle.edge_index_sorted is not None
        return (bundle.edge_index_sorted,)
    if kind == "exp_coo":
        assert bundle.exp_edge_index is not None
        return (bundle.exp_edge_index,)
    if kind == "exp_sorted":
        assert bundle.exp_edge_index_sorted is not None
        return (bundle.exp_edge_index_sorted,)
    raise ValueError(f"Unhandled repr_kind: {kind}")
