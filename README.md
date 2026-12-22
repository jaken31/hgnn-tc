# hgnn-tc

End-to-end Hopper (H200) characterization and Tensor Core optimization of **Hybrid GNNs / Graph Transformers**.

## Phase 1: H200 Baseline Characterization

Measure where full-step training time (Forward + Backward + AdamW) and 140 GB HBM3e VRAM go across modern Hybrid GNNs before writing custom Hopper kernels.

### Benchmark Matrix (`D = 256`, 4 layers, 20 warmup + 50 timed steps)
- **Graphs:** `ogbn-arxiv` (169K nodes, sparse/L2-adjacent), `Reddit` (233K nodes, dense/hub-skewed), `ogbn-products` (2.45M nodes, pure HBM3e streaming & VRAM gate)
- **Models:** `DIFFormer-s` (`use_graph=True`), `Polynormer` (`GCN` and `GAT` local), `SGFormer` (3L GCN ‖ 1L global), `Exphormer` (local + Hamiltonian expander + 4 virtual nodes)
- **Rungs:**
  - `0`: Official Eager FP32 (PyG COO `edge_index`)
  - `1`: Pre-built CSR (`A_csr` / `A_T_csr`) or pre-sorted edges + BF16
  - `2`: `torch.compile(mode="max-autotune")` + BF16

### Metrics Recorded (`torch.cuda.Event` + `nsys` user-space trace)
1. Median step time (ms) — Forward-only vs. Full Training Step
2. Peak VRAM (GB) — `torch.cuda.max_memory_allocated()`
3. `%` Dense Tensor Core GEMMs (`cuBLAS` / `CUTLASS` / `nvjet`)
4. `%` 0%-TC Sparse Kernels (`cuSPARSE` / `scatter_add` / `scatter_softmax`)
5. `%` 0%-TC Elementwise / Norm / Gating + Merged Host Gap (`wall_ms - merged_gpu_active_ms`)

## Quickstart

```bash
uv sync

# Pre-build & cache graphs (ogbn-arxiv, reddit, ogbn-products)
uv run python -m hgnn_tc.data.graphs --build-all

# Run a single unperturbed benchmark pass
CUDA_MODULE_LOADING=EAGER uv run python -m hgnn_tc.bench.run_profile \
  --graph ogbn-arxiv --model difformer_s --opt-level 1 --mode bench

# Submit Explorer H200 smoke test & Phase-1 sweep
sbatch scripts/h200_smoke.sbatch
sbatch scripts/h200_phase1.sbatch
```

## Layout

- `src/hgnn_tc/data/` — Graph loaders, symmetric `int32` CSR builder, deterministic Exphormer expander cache
- `src/hgnn_tc/ops/` — `torch.compile`-safe explicit `(A_csr, A_T_csr)` custom op
- `src/hgnn_tc/models/` — 4 Hybrid GNN models with uniform NVTX ranges (`Forward`, `SpMM`/`Sparse-Attn`, `Global-Branch`, `Backward`, `Optimizer`)
- `src/hgnn_tc/bench/` — 2-pass runner (`bench` timing/VRAM + `nsys` `cudaProfilerApi` trace)
- `src/hgnn_tc/analysis/` — `nsys` SQLite parser and kernel classifier
- `kernels/` — Reserved for Phase 2+ Hopper CUDA/PTX kernels
- `scripts/` — NURC Explorer Slurm jobs
