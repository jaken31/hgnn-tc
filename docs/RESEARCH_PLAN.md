# HGNN-TC Research Plan & Results Ledger

**Project:** `hgnn-tc` — End-to-End Hopper/Blackwell Characterization and Tensor Core Co-Execution of Hybrid GNNs / Graph Transformers  
**Lab / Hardware:** NUCAR (Northeastern University) · NURC Explorer (`A100`, `L40`, `H100`, `H200`) & AICR (`B200`, `RTX Pro 6000`)  
**Target Venues:** **ISPASS / IISWC** (Characterization + Generational Scaling + Prototype) · **IPDPS / ICS / PACT / HPCA / SC / MLSys** (Full Fused Forward+Backward Hopper Kernel)  
**Last Updated:** 2026-12-22

---

## 1. Research Thesis

Modern AI GPUs (NVIDIA Hopper H200, Blackwell B200) dedicate the vast majority of compute silicon to **Tensor Cores** (~989 TFLOP/s BF16 on H200 vs. ~67 TFLOP/s on CUDA cores — a ~15× gap). **Hybrid GNNs / Graph Transformers** (`DIFFormer-s`, `SGFormer`, `Polynormer`, `Exphormer`) are replacing plain MPNNs on large graphs by combining a **sparse local graph branch** (SpMM or sparse edge attention) with a **dense global Transformer branch** (linear attention) inside every layer.

### Core Claims
1. **The Compiler Blind Spot & Sparse–Dense Boundary Tax:** Even after removing framework overhead with prebuilt `int32` CSR, `BF16`, `torch.compile(mode="max-autotune")`, and CUDA Graphs, **~75% of H200 GPU time on `DIFFormer-s` still never touches a Tensor Core** (`30.2%` `cuSPARSE` SpMM + `45.1%` unfused elementwise/norm/reduction glue). Because `cuSPARSE` is an opaque binary library call, `torch.compile` cannot fuse across the sparse–dense boundary, forcing full-graph intermediate tensors to round-trip through HBM.
2. **Why Drop-In Tensor Core SpMM Alone Hits Amdahl's Law:** On sparse graphs like `ogbn-arxiv`, bare SpMM is only ~29–33% of a compiled `DIFFormer-s` layer. Even a 2× faster standalone drop-in SpMM yields only `~1.17×` end-to-end speedup unless paired with sparse–dense fusion. Combining **Hopper Tensor Core SpMM** with **sparse–dense fusion** attacks **73.7% of the compiled pure-BF16 layer** (and ~90%+ of end-to-end training).
3. **Zero-SpMM-Recomputation Activation Memory Reduction:** On `ogbn-products` (2.45M nodes, $D=256$), the official `DIFFormer`/`SGFormer`/`Polynormer` repos fall back to mini-batching because full-graph activations explode. Even after `torch.compile` (AOTAutograd min-cut) and pure `bf16`, 4-layer 1-head `DIFFormer-s` still saves `~48 GB` of node activations (`~57 GB` total VRAM; eager `amp_bf16` hit `92.4 GB`), while deeper (`8L/1H: ~105 GB`) and multi-head (`4L/4H: ~150+ GB`) configs OOM on 80 GB H100/A100 and 140 GB H200 respectively. Because the local SpMM branch ($A \cdot V$) combines linearly with the global attention branch, **backward never needs the forward SpMM output** (`gcn_out`), and global attention compresses into tiny $O(D^2)$ summaries (`KV` = 128 KB). A fused kernel cuts activation VRAM by **~2.2×–3× over `torch.compile(bf16)` with zero SpMM recomputation**, strictly dominating both `torch.compile` and `torch.utils.checkpoint` on the Speed–Memory Pareto frontier.
4. **Architectural Co-Design Insight (`BatchNorm` vs. `LayerNorm`):** `BatchNorm1d` (in `SGFormer`'s GCN branch and `Polynormer`'s default `post_bn=True`) requires whole-graph statistics across all $N$ nodes immediately after SpMM, creating a grid-wide synchronization barrier that blocks single-pass epilogue fusion. `LayerNorm` + shared `V` (`DIFFormer-s`) enables clean single-pass fusion.
5. **Generational Divergence (Extension for ISPASS/IISWC):** Across `A100 → H100 → H200 → B200`, Tensor Core BF16 FLOP/s scales **7.2×** while HBM bandwidth scales only **4.0×** (and H100 vs. H200 isolates pure +43% HBM3→HBM3e bandwidth on identical Hopper SMs). Consequently, the 0%-TC sparse+glue share grows worse every GPU generation unless sparse and dense branches are fused onto Tensor Cores.

---

## 2. Positioning & Literature Gap

| Prior Work | Focus | How `hgnn-tc` Differs |
|---|---|---|
| **Fomina et al. (ICML '26 Spotlight)** | IO-aware fused CSR kernels with SRAM online-softmax + backward recomputation for SpMM, reductions, `GATv2`, and sparse Graph Transformers. | Solves $O(\|E\| \cdot H)$ edge-softmax OOMs (`GATv2` / `Exphormer`), **not** parallel SpMM + dense global linear attention (`DIFFormer-s`, `SGFormer`, `Polynormer`). *(Strong drop-in SpMM baseline to evaluate against.)* |
| **Fused3S, DF-GNN, SpG-Attention (SC '26), GALA** | Edge-wise **3S sparse softmax attention** (`SDDMM → Softmax → SpMM`) for GAT / Exphormer. | Strictly 3S edge-softmax; do **not** target parallel **SpMM + Dense Global Linear Attention** Hybrid GNNs. |
| **TorchGT (SC '24), BudgetGT (2026)** | Distributed multi-GPU full-graph GT training using approximate attention (*Dual-interleaved Attention*, budgeted random-walk sampling) + memory planners. | Modify the attention algorithm (lossy approximations) and distribute across multiple GPUs; do **not** perform lossless single-GPU linear-GT kernel fusion. |
| **FlashAttention 1/2/3, FlashLinearAttention (FLA)** | Dense quadratic attention or **causal 1D chunkwise** linear attention for LLMs. | Graph linear attention is **non-causal (whole-graph)** and coupled in parallel with an irregular sparse SpMM sharing `V`. |
| **VCSR-TC / VCSR-WGMMA (NUCAR), DTC-SpMM, cuTeSpMM** | Standalone drop-in Tensor Core SpMM kernels (unstructured pruning or standalone $A \cdot X$). | Drop-in SpMM alone hits the sparse–dense boundary wall on Hybrid GNNs; `hgnn-tc` builds on lossless TC-SpMM by fusing the dense global branch and epilogue (forward + backward). |
| **MaxK-GNN (ASPLOS '24), EXACT, RevGNN, SAR** | Lossy top-$k$ sparsity / lossy activation compression / reversible architecture changes / distributed rematerialization. | `hgnn-tc` is **100% lossless** on unmodified Hybrid GNN math on a single GPU. |
| **`torch.utils.checkpoint`** | Generic layer activation checkpointing. | Re-runs expensive irregular SpMM during backward (+30–50% slowdown); `hgnn-tc` avoids SpMM recomputation completely. *(Mandatory evaluation baseline.)* |

---

## 3. Experimental Methodology

### Benchmark Matrix
- **Anchor Graphs (3 Regimes, all verified symmetric `int32` CSR):**
  1. `ogbn-arxiv` — 169,343 nodes, 2.32M edges (avg deg 13.7): sparse, L2-adjacent, glue/fusion-heavy.
  2. `reddit` — 232,965 nodes, 114.6M edges (avg deg 492.0): dense/hub-skewed, SpMM-dominated.
  3. `ogbn-products` — 2,449,029 nodes, 123.7M edges (avg deg 50.5): pure HBM3e streaming & VRAM gate.
- **Models (Official Reference Math, $D=256$):**
  1. `DIFFormer-s` (4L, `heads=1`, `use_graph=True`, shared `V`, global L2 norm, `LayerNorm`)
  2. `SGFormer` (3L GCN with `BatchNorm1d` ‖ 1L global linear attention with `LayerNorm`)
  3. `Polynormer-GCN` (7L local GCN with `BatchNorm1d` + multiplicative `LN(h * x)` + 2L global sigmoid attention)
  4. `Polynormer-GAT` (7L local GAT + 2L global attention — edge-attention reference)
  5. `Exphormer` (4L, 4H sparse attention over local + 5-regular Hamiltonian expander + 4 virtual nodes)
- **Optimization Ladder (Rungs) & Ablations:**
  - `opt-level 0`: Official eager PyG COO `edge_index`, `FP32`.
  - `opt-level 1`: Prebuilt symmetric `int32` CSR (or dst-sorted edges), `amp_bf16` and pure `bf16`.
  - `opt-level 2`: `torch.compile(mode="max-autotune", dynamic=False)` + CUDA Graphs, `amp_bf16` and pure `bf16`.
  - `microbench`: Times forward+backward of `(1) full layer`, `(2) bare SpMM`, `(3) linear projections` on identical tensors to compute `fusion_ceiling = layer_ms / (spmm_ms + proj_ms)`.
  - *(Phase 2 baselines to add)*: `torch.compile + torch.utils.checkpoint` and direct tuned `cuSPARSE` (`ALG2`/`ALG3`).

### Measurement & Profiling Guardrails (100% User-Space on NURC)
- Separate processes for unperturbed timing (`--mode bench`, `torch.cuda.Event`, 20 warmup + 50 timed steps) and tracing (`--mode nsys`).
- `nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop` — `--cuda-graph-trace=node` is required so compiled CUDA Graph kernels appear in `CUPTI_ACTIVITY_KIND_KERNEL`.
- `parse_nsys.py` drops boundary steps (`steps[1:-1]`), merges overlapping GPU intervals (`host_gap_ms = wall_ms - merged_gpu_active_ms`), and audits unclassified GPU time (`< 1%` gate).
- Precomputed integer `train_idx` eliminates per-step boolean-mask GPU→CPU syncs.
- `LD_PRELOAD` is temporarily popped around `triton.runtime.build.platform_key()` during `nsys` + `opt-level 2` runs to prevent profiler injection failures.
- **VRAM Reporting Note:** Under `opt-level 2` CUDA Graphs, `reset_peak_memory_stats()` after warmup misses static graph-pool allocations in `peak_vram_gb`; use `peak_reserved_gb` (or read peak allocated before reset) for true Rung-2 VRAM.

---

## 4. Phase 1 H200 Results Ledger (Verified)

### 4.1 Graph Cache & Symmetry Gate (`Job 12837745`, H200 140 GB, CUDA 12.8)
| Graph | Nodes ($N$) | Features ($F$) | Classes ($C$) | Undirected Edges ($E$) | Avg Deg | `A_csr` nnz (`int32`) | Exphormer $E_{\text{exp}}$ | Symmetry Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ogbn-arxiv` | 169,343 | 128 | 40 | 2,315,598 | 13.7 | 2,484,941 | 4,686,404 | **PASS** |
| `reddit` | 232,965 | 602 | 41 | 114,615,892 | 492.0 | 114,848,857 | 117,877,406 | **PASS** |
| `ogbn-products` | 2,449,029 | 100 | 47 | 123,718,024 | 50.5 | 126,167,053 | 158,004,434 | **PASS** |

- `csr_spmm` self-test on H200: FP32 parity **OK**, BF16 parity **OK**, `torch.compile(mode="max-autotune", fullgraph=True)` **OK (0 graph breaks)**.

### 4.2 `ogbn-arxiv` `DIFFormer-s` End-to-End & `nsys` Breakdown (Rung 2 Compiled)
- **`amp_bf16`:** `fwd = 4.89 ms`, `train = 14.63 ms` (`p10=14.62`, `p90=14.65`), `peak_reserved = 4.36 GB`
- **Pure `bf16`:** `fwd = 4.76 ms`, `train = 14.41 ms` (`p10=14.40`, `p90=14.43`), `peak_reserved = 4.14 GB` *(only 1.5–2.5% faster than `amp_bf16` — proves compiled baseline is fair)*
- **`nsys` kernel audit (`amp_bf16` Rung 2, `--cuda-graph-trace=node`):**
  - `wall = 15.11 ms`, `gpu_active = 14.41 ms`, `host_gap = 0.70 ms` (**4.64%**), **`unclassified_gpu = 0.00%`**
  - **GPU time split:** **24.68%** Dense Tensor Core GEMMs · **30.19%** Sparse 0%-TC (`cuSPARSE`) · **45.13%** Elementwise/Norm/Reduction 0%-TC (**75.32% total 0%-TC**)

### 4.3 `ogbn-arxiv` Single-Layer Microbenchmark (`fusion_ceiling`, $D=256$)
| Model | Rung | Precision | Full Layer (`ms`) | Bare SpMM (`ms`) | Projections (`ms`) | Unfused Glue (`ms`, `%`) | Fusion-Only Ceiling | Est. Layers Total (`ms`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`DIFFormer-s`** (4L) | 1 (eager) | `amp_bf16` | 9.716 | 0.947 | 1.153 | 7.616 (78.4%) | **4.63×** | 38.86 |
| **`DIFFormer-s`** (4L) | 1 (eager) | `bf16` | 9.031 | 0.947 | 0.935 | 7.150 (79.2%) | **4.80×** | 36.13 |
| **`DIFFormer-s`** (4L) | **2 (compiled)** | `amp_bf16` | 3.672 | 1.082 | 1.048 | 1.542 (42.0%) | **1.72×** | 14.69 |
| **`DIFFormer-s`** (4L) | **2 (compiled)** | **`bf16`** | **3.352** | **1.086** | **0.882** | **1.385 (41.3%)** | **1.70×** | **13.41** |
| `SGFormer` (3L GCN) | 1 (eager) | `amp_bf16` | 2.129 | 0.951 | 0.357 | 0.821 (38.6%) | 1.63× | 6.39 |
| `SGFormer` (3L GCN) | 1 (eager) | `bf16` | 1.767 | 0.948 | 0.160 | 0.658 (37.2%) | 1.59× | 5.30 |
| `SGFormer` (3L GCN) | 2 (compiled) | `amp_bf16` | 2.008 | 1.086 | 0.459 | 0.463 (23.1%) | 1.30× | 6.02 |
| `SGFormer` (3L GCN) | 2 (compiled) | `bf16` | 1.767 | 1.085 | 0.370 | 0.312 (17.6%) | 1.21× | 5.30 |
| `Polynormer-GCN` (7L) | 1 (eager) | `amp_bf16` | 4.223 | 0.949 | 1.050 | 2.224 (52.7%) | 2.11× | 29.56 |
| `Polynormer-GCN` (7L) | 1 (eager) | `bf16` | 3.478 | 0.948 | 0.812 | 1.719 (49.4%) | 1.98× | 24.35 |
| `Polynormer-GCN` (7L) | 2 (compiled) | `amp_bf16` | 2.686 | 1.087 | 1.017 | 0.582 (21.7%) | 1.28× | 18.80 |
| `Polynormer-GCN` (7L) | 2 (compiled) | `bf16` | 2.479 | 1.089 | 0.860 | 0.530 (21.4%) | 1.27× | 17.35 |

**Decision:** **`DIFFormer-s` is locked in as the primary Phase-2 kernel target.** Even in pure `bf16` + `torch.compile`, `DIFFormer-s` retains **41.3% unfused glue** (`1.70×` fusion-only ceiling) and **73.7% combined SpMM + glue** (`3.8×` combined ceiling), whereas `SGFormer` (`1.21×`) and `Polynormer-GCN` (`1.27×`) are already mostly fused by Inductor and blocked by `BatchNorm1d`.

### 4.4 `ogbn-products` VRAM Gate (Rung 1 Eager `amp_bf16`, $D=256$, H200 140 GB)
| Model | Forward (`ms`) | Full Train Step (`ms`) | Peak Allocated (`GB`) | Peak Reserved (`GB`) | Status |
|---|---:|---:|---:|---:|---|
| **`DIFFormer-s`** (4L, 1H) | 250.3 | **816.8** | **92.42** *(eager)* | **98.56** | **OK** *(see compiled VRAM audit below)* |
| **`SGFormer`** (3L+1L, 1H) | 147.1 | 373.2 | 57.84 | 59.68 | OK |
| **`Polynormer-GCN`** (7L+2L, 1H) | 380.0 | **917.4** | **122.47** *(eager)* | **125.41** | **OK** |
| **`Polynormer-GAT`** (7L+2L, 1H) | — | — | >72.2 (+120.3 req) | — | **OOM on 140 GB H200** *(unfused PyG edge attention)* |
| **`Exphormer`** (4L, 4H) | — | — | >99.1 (+75.3 req) | — | **OOM on 140 GB H200** *(unfused 3S edge attention)* |

**Rigorous `DIFFormer-s` VRAM Audit (Projected from `saved_tensors_hooks` + `aot_eager` min-cut to $N=2.45\text{M}$):**
- **Eager `amp_bf16`:** `93.5 GB` peak (matches H200 `92.42 GB` within ~1%; ~20 GB came from eager `.float()` copies in `vector_norm`, now fixed via `vector_norm(..., dtype=torch.float32)`, and ~15 GB from FP32 `LayerNorm` outputs).
- **`torch.compile` min-cut (4L, 1H):** **`62.7 GB` (`amp_bf16`) / `54.9 GB` (pure `bf16`)** (+~2 GB graph → **fits on 80 GB H100/A100**, though still 96% activation bloat for a `<10 MB` model!).
- **`torch.utils.checkpoint` (4L, 1H, pure `bf16`):** `31.0 GB` peak (at the cost of re-running SpMM during backward).
- **True compiled OOM regimes (`torch.compile` pure `bf16`):** **`8L/1H` (~105 GB → OOMs on 80 GB H100/A100)** and **`4L/4H` (~150+ GB → OOMs even on 140 GB H200)** — whereas zero-SpMM-recomputation fusion stays at **`~24–28 GB` (4L/1H)** and **`~35–45 GB` (8L/1H or 4L/4H)**. Exact H200 Rung-2 `ogbn-products` VRAM will be confirmed directly in `h200_phase1.sbatch`.
- *(Note: `Polynormer-GAT` and `Exphormer` OOMs above are unfused PyTorch baselines; IO-aware 3S edge-softmax kernels like Fomina et al. ICML '26 / DF-GNN already address that specific $O(|E|)$ bottleneck.)*

---

## 5. Phased Execution Roadmap

### Phase 1 — Multi-Regime & Multi-Generation Characterization *(Current)*
- [x] Build graph loaders, symmetric `int32` CSR builder, compile-safe `csr_spmm`, 5 official-math models, `bench`/`nsys`/`microbench` runner, and SQLite parser.
- [x] Complete H200 smoke validation (`Job 12837745`) confirming 0 graph breaks, 0% unclassified kernels, `DIFFormer-s` target selection, and `ogbn-products` VRAM cliff.
- [ ] Run full 3-graph H200 sweep (`sbatch scripts/h200_phase1.sbatch`) → analyze `summary_{ogbn-arxiv,reddit,ogbn-products}.csv` and `microbench_*.jsonl`.
- [ ] Add `torch.utils.checkpoint` baseline + multi-head (`H=4`) / depth (`8L`) VRAM scaling check on `ogbn-products`.
- [ ] *(Generational extension for ISPASS/IISWC)* Run the same Phase-1 sweep on **A100**, **H100**, and **Blackwell B200 (AICR)** to measure Ampere→Hopper→Blackwell 0%-TC divergence and H100→H200 pure-HBM bandwidth scaling.

### Phase 2 — Lossless Fused Hopper Tensor Core Kernel (`kernels/`)
Target: **`DIFFormerLayer`** (2-pass forward + zero-SpMM-recomputation backward):
1. **Pass 1 (Projections + Whole-Graph Summaries):** Fused QKV GEMM (`[Q, K, V] = h @ W_qkv`) + fused global reductions (`||Q||_2`, `||K||_2`, `k_mean`, `v_mean`, `KV = (K^T V)/N` = 128 KB).
2. **Pass 2 (Hero Fused Hopper Kernel):** Hopper Tensor Core SpMM (`A @ V`, building on lossless compact-`col_ids` / `WGMMA` tiles) fused in-register with global linear attention (`(Q·KV + v_mean) / (Q·k_mean + 1)`), branch blending, residual add, `LayerNorm`, and `Dropout` — writing only the final layer output to HBM.
3. **Milestone 2a:** Forward fused kernel + numerical parity vs. PyTorch + forward speedup across all 3 graphs.
4. **Milestone 2b:** Zero-SpMM-recomputation fused backward kernel + end-to-end training speedup & ~2.2×–3× VRAM reduction vs. `torch.compile(bf16)`, `torch.utils.checkpoint`, tuned `cuSPARSE`, and Fomina et al. (ICML '26) drop-in SpMM.
5. **Milestone 2c:** Generalize to `H=4`, `D ∈ {128, 256, 512}`, and `Polynormer(post_bn=False)` / `SGFormer` LN ablation; verify lossless training accuracy.
