from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.datasets import Reddit
from torch_geometric.utils import (
    add_self_loops,
    coalesce,
    remove_self_loops,
    to_undirected,
)

ANCHOR_GRAPHS = ("ogbn-arxiv", "reddit", "ogbn-products")


@dataclass
class GraphBundle:
    name: str
    num_nodes: int
    num_features: int
    num_classes: int
    num_virtual: int
    x: torch.Tensor
    y: torch.Tensor
    train_mask: torch.Tensor

    edge_index: Optional[torch.Tensor] = None

    # Linear SpMM (DIFFormer-s, SGFormer, Polynormer-GCN)
    A_csr: Optional[torch.Tensor] = None
    A_T_csr: Optional[torch.Tensor] = None
    # Standalone dense CSR arrays (_base is None) so torch.compile never inspects sparse_csr._base
    csr_tensors: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    csr_T_tensors: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

    # 3S Sparse Attention (Polynormer-GAT)
    edge_index_sorted: Optional[torch.Tensor] = None

    # Exphormer
    exp_edge_index: Optional[torch.Tensor] = None
    exp_edge_index_sorted: Optional[torch.Tensor] = None

    def to_gpu(
        self,
        device: torch.device,
        dtype: torch.dtype,
        repr_kind: str,
    ) -> GraphBundle:
        x_gpu = self.x.to(device=device, dtype=dtype, non_blocking=True)
        y_gpu = self.y.to(device=device, non_blocking=True)
        mask_gpu = self.train_mask.to(device=device, non_blocking=True)

        edge_index = A_csr = A_T_csr = edge_index_sorted = None
        csr_tensors = csr_T_tensors = None
        exp_edge_index = exp_edge_index_sorted = None

        if repr_kind == "coo": 
            assert self.edge_index is not None
            edge_index = self.edge_index.to(device=device, non_blocking=True)
        elif repr_kind == "csr":
            assert self.A_csr is not None
            crow_gpu = self.A_csr.crow_indices().to(device=device, non_blocking=True)
            col_gpu = self.A_csr.col_indices().to(device=device, non_blocking=True)
            val_gpu = self.A_csr.values().to(device=device, dtype=dtype, non_blocking=True)
            with torch.sparse.check_sparse_tensor_invariants(False):
                A_csr = torch.sparse_csr_tensor(
                    crow_gpu,
                    col_gpu,
                    val_gpu,
                    size=(self.num_nodes, self.num_nodes),
                )
            A_T_csr = A_csr
            csr_tensors = (crow_gpu, col_gpu, val_gpu)
            csr_T_tensors = csr_tensors
        elif repr_kind == "coo_sorted":
            assert self.edge_index_sorted is not None
            edge_index_sorted = self.edge_index_sorted.to(device=device, non_blocking=True)
        elif repr_kind == "exp_coo":
            assert self.exp_edge_index is not None
            exp_edge_index = self.exp_edge_index.to(device=device, non_blocking=True)
        elif repr_kind == "exp_sorted":
            assert self.exp_edge_index_sorted is not None
            exp_edge_index_sorted = self.exp_edge_index_sorted.to(device=device, non_blocking=True)
        else:
            raise ValueError(f"Unknown repr_kind: {repr_kind}")
        
        return GraphBundle(
            name=self.name,
            num_nodes=self.num_nodes,
            num_features=self.num_features,
            num_classes=self.num_classes,
            num_virtual=self.num_virtual,
            x=x_gpu,
            y=y_gpu,
            train_mask=mask_gpu,
            edge_index=edge_index,
            A_csr=A_csr,
            A_T_csr=A_T_csr,
            csr_tensors=csr_tensors,
            csr_T_tensors=csr_T_tensors,
            edge_index_sorted=edge_index_sorted,
            exp_edge_index=exp_edge_index,
            exp_edge_index_sorted=exp_edge_index_sorted,
        )

def repr_kind_for(model: str, opt_level: int) -> str:
    """Map model and compiler optimization levels to the exact single edge representation to place on GPU"""
    if model == "exphormer":
        return "exp_coo" if opt_level == 0 else "exp_sorted"
    if opt_level == 0:
        return "coo"
    if model == "polynormer_gat":
        return "coo_sorted"
    return "csr"  # DIFFormer-s, SGFormer, Polynormer-GCN

def _load_raw(
        name:str, data_dir: Path
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1") #OGB PyG loader breaks under PyTorch 2.6+ -> default weights_only = True

    if name == "ogbn-arxiv":
        ds = PygNodePropPredDataset(name="ogbn-arxiv", root=str(data_dir))
        data = ds[0]
        num_nodes = data.num_nodes
        x = data.x.to(torch.float32)
        edge_index = to_undirected(data.edge_index, num_nodes=num_nodes)
        y = data.y.view(-1).to(torch.long)
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[ds.get_idx_split()["train"]] = True
        num_classes = int(ds.num_classes)
    elif name == "reddit":
        raw_dir = data_dir / "reddit" / "raw"
        if (raw_dir / "adj_indptr.npy").exists():
            # Direct loader for Figshare/CSR Reddit mirror (avoids data.dgl.ai 503 outages)
            indptr = np.load(raw_dir / "adj_indptr.npy")
            indices = np.load(raw_dir / "adj_indices.npy")
            x = torch.from_numpy(np.load(raw_dir / "attr_matrix.npy")).to(torch.float32)
            y = torch.from_numpy(np.load(raw_dir / "labels.npy")).view(-1).to(torch.long)
            num_nodes = x.shape[0]
            counts = torch.from_numpy(np.diff(indptr)).to(torch.long)
            row = torch.repeat_interleave(torch.arange(num_nodes, dtype=torch.long), counts)
            col = torch.from_numpy(indices.astype(np.int64, copy=False))
            edge_index = torch.stack([col, row], dim=0)
            del indptr, indices, counts, row, col
            train_mask = torch.zeros(num_nodes, dtype=torch.bool)
            train_mask[: int(0.66 * num_nodes)] = True
            num_classes = int(y.max().item()) + 1
        else:
            ds = Reddit(root=str(data_dir / "reddit"))
            data = ds[0]
            num_nodes = data.num_nodes
            x = data.x.to(torch.float32)
            edge_index = coalesce(data.edge_index, num_nodes=num_nodes)
            y = data.y.view(-1).to(torch.long)
            train_mask = data.train_mask.to(torch.bool)
            num_classes = int(ds.num_classes)
    elif name == "ogbn-products":
        ds = PygNodePropPredDataset(name="ogbn-products", root=str(data_dir))
        data = ds[0]
        num_nodes = data.num_nodes
        x = data.x.to(torch.float32)
        edge_index = data.edge_index
        y = data.y.view(-1).to(torch.long)
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[ds.get_idx_split()["train"]] = True
        num_classes = int(ds.num_classes)
    else:
        raise ValueError(f"Graph {name} isn't supported, expected one of {ANCHOR_GRAPHS}.")

    edge_index, _ = remove_self_loops(edge_index)
    return x.contiguous(), y.contiguous(), train_mask.contiguous(), edge_index.contiguous(), num_classes


def _sort_by_dst(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Sort edges by dst and src with 64-bit composite key"""
    key = edge_index[1].to(torch.int64) * num_nodes + edge_index[0].to(torch.int64)
    perm = torch.argsort(key)
    del key 
    return edge_index[:, perm].contiguous()

def _build_norm_csr(
        edge_index: torch.Tensor, num_nodes: int 
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a symmetric normalized D^-1/2 (A + I) D^-1/2 CSR arrays with int32 indices."""
    ei, _ = add_self_loops(edge_index, num_nodes=num_nodes)
    # Row = dst, col = src so Y = A * X aggregates all incoming neighbor msg to dst
    col, row = ei[0], ei[1]
    
    deg = torch.bincount(row, minlength=num_nodes).to(torch.float32)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt.masked_fill_(torch.isinf(deg_inv_sqrt), 0.0)
    val = deg_inv_sqrt[row] * deg_inv_sqrt[col]

    #Single pass sort keeps col asecnding for cuSPARSE + L2 locality
    key = row.to(torch.int64) * num_nodes + col.to(torch.int64)
    perm = torch.argsort(key)
    row, col, val = row[perm], col[perm], val[perm]
    del key, perm

    counts = torch.bincount(row, minlength=num_nodes)
    crow = torch.empty(num_nodes + 1, dtype=torch.int32)
    crow[0] = 0
    crow[1:] = torch.cumsum(counts, dim=0, dtype=torch.int32)

    col_i32 = col.to(torch.int32).contiguous()
    return crow, col_i32, val.contiguous()

def _build_exphormer_edges(
        edge_index:torch.Tensor,
        num_nodes: int,
        d_expander: int = 5,
        num_virtual: int = 4,
        seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    local_ei, _ = add_self_loops(edge_index, num_nodes=num_nodes)

    g = torch.Generator().manual_seed(seed)
    exp_list = []
    for _ in range(d_expander):
        p = torch.randperm(num_nodes, generator=g, dtype=torch.int64)
        exp_list.append(torch.stack([p, torch.roll(p, shifts=-1)], dim=0))

    real = torch.arange(num_nodes, dtype=torch.int64)
    virt_list = []
    for v in range(num_nodes, num_nodes + num_virtual):
        v_col = torch.full((num_nodes,), v, dtype=torch.int64)
        virt_list.append(torch.stack([real, v_col], dim=0))
        virt_list.append(torch.stack([v_col, real], dim=0))
        virt_list.append(torch.tensor([[v], [v]], dtype=torch.int64))

    exp_edge_index = torch.cat([local_ei, *exp_list, *virt_list], dim=1).contiguous()
    exp_edge_index_sorted = _sort_by_dst(exp_edge_index, num_nodes + num_virtual)
    return exp_edge_index, exp_edge_index_sorted

def load_graph(
    name: str,
    data_dir: str | Path = "data/raw",
    cache_dir: str | Path | None = None,
    rebuild: bool = False,
) -> GraphBundle:
    """Load preprocessed GraphBundle from disk cache, building it once if missing."""
    data_dir = Path(data_dir)
    if cache_dir is None:
        cache_dir = Path(os.environ.get("GRAPH_CACHE_DIR", "data/cache"))
    else:
        cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_path = cache_dir / f"{name}.pt"
    if cache_path.exists() and not rebuild:
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    else:
        x, y, train_mask, edge_index, num_classes = _load_raw(name, data_dir)
        num_nodes, num_features = x.shape
        num_virtual = 4

        csr_crow, csr_col, csr_val = _build_norm_csr(edge_index, num_nodes)
        ei_sl, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        edge_index_sorted = _sort_by_dst(ei_sl, num_nodes)
        exp_ei, exp_ei_sorted = _build_exphormer_edges(
            edge_index, num_nodes, d_expander=5, num_virtual=num_virtual, seed=42
        )

        payload = {
            "name": name,
            "num_nodes": num_nodes,
            "num_features": num_features,
            "num_classes": num_classes,
            "num_virtual": num_virtual,
            "x": x,
            "y": y,
            "train_mask": train_mask,
            "edge_index": edge_index,
            "csr_crow": csr_crow,
            "csr_col": csr_col,
            "csr_val": csr_val,
            "edge_index_sorted": edge_index_sorted,
            "exp_edge_index": exp_ei,
            "exp_edge_index_sorted": exp_ei_sorted,
        }
        torch.save(payload, cache_path)

    N = payload["num_nodes"]
    csr_tensors = (payload["csr_crow"], payload["csr_col"], payload["csr_val"])
    with torch.sparse.check_sparse_tensor_invariants(False):
        A_csr = torch.sparse_csr_tensor(
            csr_tensors[0],
            csr_tensors[1],
            csr_tensors[2],
            size=(N, N),
        )

    return GraphBundle(
        name=payload["name"],
        num_nodes=N,
        num_features=payload["num_features"],
        num_classes=payload["num_classes"],
        num_virtual=payload["num_virtual"],
        x=payload["x"],
        y=payload["y"],
        train_mask=payload["train_mask"],
        edge_index=payload["edge_index"],
        A_csr=A_csr,
        A_T_csr=A_csr,
        csr_tensors=csr_tensors,
        csr_T_tensors=csr_tensors,
        edge_index_sorted=payload["edge_index_sorted"],
        exp_edge_index=payload["exp_edge_index"],
        exp_edge_index_sorted=payload["exp_edge_index_sorted"],
    )


def _verify_bundle(b: GraphBundle) -> None:
    assert b.A_csr is not None
    assert b.A_csr.crow_indices().dtype == torch.int32
    assert b.A_csr.col_indices().dtype == torch.int32
    assert b.A_csr.values().isfinite().all()
    assert b.edge_index_sorted is not None
    assert torch.all(b.edge_index_sorted[1, :-1] <= b.edge_index_sorted[1, 1:])
    assert b.exp_edge_index is not None and b.exp_edge_index_sorted is not None
    assert b.exp_edge_index.shape == b.exp_edge_index_sorted.shape
    assert torch.all(b.exp_edge_index_sorted[1, :-1] <= b.exp_edge_index_sorted[1, 1:])
    
    N = b.num_nodes
    crow = b.A_csr.crow_indices().to(torch.int64)
    col = b.A_csr.col_indices().to(torch.int64)
    val = b.A_csr.values()
    
    row = torch.repeat_interleave(torch.arange(N, dtype=torch.int64), crow[1:] - crow[:-1])
    
    k_fwd = row * N + col
    k_rev = col * N + row
    perm = torch.argsort(k_rev)
    assert torch.equal(k_fwd, k_rev[perm]), f"[{b.name}] Adjacency structure is NOT symmetric"
    assert torch.allclose(val, val[perm], atol=1e-6), f"[{b.name}] Normalized weights are NOT symmetric"

    E = b.edge_index.shape[1]
    print(
        f"[{b.name}] N={b.num_nodes:,} | F={b.num_features} | C={b.num_classes} | "
        f"E={E:,} (avg_deg={E / b.num_nodes:.1f}) | "
        f"A_csr_nnz={b.A_csr._nnz():,} (int32) | "
        f"E_exp={b.exp_edge_index.shape[1]:,} | OK"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-build and cache anchor graphs.")
    parser.add_argument("--graph", choices=ANCHOR_GRAPHS, default=None)
    parser.add_argument("--build-all", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    targets = ANCHOR_GRAPHS if args.build_all else ([args.graph] if args.graph else ["ogbn-arxiv"])
    for name in targets:
        bundle = load_graph(name, data_dir=args.data_dir, cache_dir=args.cache_dir, rebuild=args.rebuild)
        _verify_bundle(bundle)


if __name__ == "__main__":
    main()
