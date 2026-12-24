# hgnn-tc

End-to-end Hopper/Blackwell GPU characterization and Tensor Core optimization of **Hybrid GNNs / Graph Transformers**.

See [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) for the full research thesis, literature positioning, H200 experimental ledger, and Phase-2 fused kernel roadmap.

## Phase 1: H200 Baseline Characterization

Measure where full-step training time (Forward + Backward + AdamW) and 140 GB HBM3e VRAM go across modern Hybrid GNNs—and quantify the single-layer fusion ceiling—before writing custom Hopper kernels.

### Benchmark Matrix (`D = 256`, 20 warmup + 50 timed steps)
- **Graphs (verified symmetric `int32` CSR):**
  - `ogbn-arxiv` (169K nodes, avg deg 13.7 — sparse / L2-adjacent)
  - `reddit` (233K nodes, avg deg 492.0 — dense / hub-skewed)
  - `ogbn-products` (2.45M nodes, avg deg 50.5 — pure HBM3e streaming & VRAM gate)
- **Models (official reference math):**
  - `difformer_s` (4L, 1H, shared-`V` SpMM ‖ global linear attention, `LayerNorm`)
  - `sgformer` (3L GCN with `BatchNorm1d` ‖ 1L global linear attention with `LayerNorm`)
  - `polynormer_gcn` (7L local GCN with `BatchNorm1d` + multiplicative `LN(h * x)` → 2L global sigmoid attention)
  - `polynormer_gat` (7L local GAT → 2L global sigmoid attention)
  - `exphormer` (4L, 4H sparse attention over local + 5-regular expander + 4 virtual nodes)
- **Optimization Levels (`--opt-level`) & Precision (`--precision`):**
  - `0`: Official eager `FP32` (PyG COO `edge_index`)
  - `1`: Prebuilt `int32` CSR (`A_csr` / `A_T_csr`) or dst-sorted edges + `amp_bf16` or pure `bf16`
  - `2`: `torch.compile(mode="max-autotune", dynamic=False)` + CUDA Graphs + `amp_bf16` or pure `bf16`

### Key Smoke Results on H200 (`ogbn-arxiv` & `ogbn-products`)
- **`DIFFormer-s` (`ogbn-arxiv`, Rung 2 compiled):** `14.63 ms/step` (`amp_bf16`) vs. `14.41 ms/step` (pure `bf16`); `nsys` (`amp_bf16`) shows `4.64%` host gap, `0.00%` unclassified kernels, and `24.7%` dense GEMMs / `30.2%` `cuSPARSE` SpMM / `45.1%` elementwise+norm. At $D=256$, even dense GEMMs are HBM-bandwidth bound (`128 < 206 FLOP/Byte`), making unfused HBM round-trips the primary bottleneck.
- **Preliminary isolated-layer timing (Rung 2 pure `bf16`):** `DIFFormer-s` (`3.35 ms`, `41%` remainder outside SpMM+QKV) vs. `Polynormer-GCN` (`2.48 ms`, `21%`) vs. `SGFormer` (`1.77 ms`, `18%`). *(To be replaced with `(8L − 4L) / 4` real-step per-layer accounting to remove ~±10% CUDA Graph input-copy bias.)*
- **`ogbn-products` VRAM gate (Rung 1 eager `amp_bf16`, 1 head):** `DIFFormer-s` uses **92.4 GB** (`817 ms/step`) and `Polynormer-GCN` uses **122.5 GB** (`917 ms/step`), while unfused `Polynormer-GAT` and `Exphormer` OOM on 140 GB H200. Under `torch.compile` min-cut + pure `bf16`, 4L/1H `DIFFormer-s` drops to `~55 GB` (**projected**), OOMing on 80 GB / 140 GB GPUs at deeper (`8L`) or multi-head (`4H`) configs.

## Quickstart

```bash
uv sync

# Pre-build, cache, and symmetry-verify all 3 anchor graphs
uv run python -m hgnn_tc.data.graphs --build-all

# Run a single unperturbed benchmark pass
CUDA_MODULE_LOADING=EAGER uv run python -m hgnn_tc.bench.run_profile \
  --graph ogbn-arxiv --model difformer_s --opt-level 2 --precision bf16 --mode bench

# Run a single-layer fusion-ceiling microbenchmark
CUDA_MODULE_LOADING=EAGER uv run python -m hgnn_tc.bench.run_profile \
  --graph ogbn-arxiv --model difformer_s --opt-level 2 --precision bf16 --mode microbench

# Submit Explorer H200 smoke test & full 3-graph Phase-1 sweep
sbatch scripts/h200_smoke.sbatch
sbatch scripts/h200_phase1.sbatch
```

## Layout

- `docs/RESEARCH_PLAN.md` — Unified research thesis, literature positioning, H200 results ledger, and Phase-2 roadmap
- `src/hgnn_tc/data/` — Graph loaders, symmetric `int32` CSR builder + symmetry check, deterministic Exphormer expander cache
- `src/hgnn_tc/ops/` — `torch.compile`-safe explicit `(A_csr, A_T_csr)` custom SpMM op with autograd + parity self-test
- `src/hgnn_tc/models/` — Official-math Hybrid GNN implementations with `microbench_spec()` and uniform NVTX ranges
- `src/hgnn_tc/bench/` — Runner supporting `bench`, `nsys`, `torchprof`, and `microbench` across `fp32` / `amp_bf16` / pure `bf16`
- `src/hgnn_tc/analysis/` — `nsys` SQLite parser (with `--cuda-graph-trace=node` support) and kernel classifier
- `src/hgnn_tc/ops/difformer_stack.py` — Work in progress: memory-saving DIFFormer-s layer (forward + LayerNorm backward done, not yet used by the model). Self-test: `uv run python -m hgnn_tc.ops.difformer_stack`
- `kernels/` — Reserved for Phase-2+ fused Hopper CUDA/PTX kernels
- `scripts/` — NURC Explorer Slurm jobs (`h200_smoke.sbatch`, `h200_phase1.sbatch`)
