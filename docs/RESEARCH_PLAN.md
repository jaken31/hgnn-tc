# HGNN-TC: Research Plan & H200 Results

**NUCAR (Northeastern University)** · **Hardware:** NURC Explorer (`A100`, `L40`, `H100`, `H200`) & AICR (`B200`)  
**Two-Paper Roadmap:**
- **Paper 1 (Characterization):** **IISWC '27** *(~late May 2027; check CFP — keep custom kernel design out so Paper 2 is not scooped)*
- **Paper 2 (Fused Kernel):** **PPoPP '28** *(~early Aug 2027; check CFP — SC '27 in April is too tight for fwd+bwd+baselines)*  
**Updated:** 2026-12-24

---

## Executive Summary

Modern **Hybrid GNNs / Graph Transformers** (`DIFFormer-s`, `SGFormer`, `Polynormer`, `Exphormer`) pair a sparse local graph branch with a dense global Transformer branch in every layer. At typical graph hidden widths ($D = 256$), even standalone dense BF16 GEMMs have an arithmetic intensity of only **128 FLOP/Byte**—below the H200's **206 FLOP/Byte** ridge point—making the entire layer **HBM-bandwidth and activation-memory bound**.

Even after applying prebuilt `int32` CSR, `BF16`, `torch.compile(mode="max-autotune")`, and CUDA Graphs, compilers cannot fuse across the opaque `cuSPARSE` SpMM call, forcing full-graph intermediate tensors to round-trip through HBM and inflating activation memory on `ogbn-products` (2.45M nodes) to the point where official repos fall back to mini-batching on 80 GB GPUs.

Because standalone GPU SpMM is heavily crowded (`FlashSparse`, `Voltrix`, `Libra`, `TileSpMM`, `AsyncSparse`) and 3S edge-softmax attention is already covered (`Fomina et al. ICML '26`, `SpG-Attention SC '26`, `DF-GNN`), **`hgnn-tc`** targets the open gap above them: **bandwidth- and memory-optimal sparse–dense fusion for linear-attention Hybrid GNNs**, built in **CUDA C++** (portable CUDA C++ first to lock down math/memory across GPU generations, then Hopper `WGMMA`/`TMA` PTX specialization).

---

## 1. Core Research Story (Bytes & Memory First)

1. **Lead With HBM Bytes, Not Tensor Core Share:** At $D = 256$, a BF16 $(N, 256) \times (256, 256)$ GEMM moves $4ND$ bytes for $2ND^2$ FLOPs (`128 FLOP/Byte < 206` H200 ridge point). The core bottleneck is **redundant HBM round-trips at compiler-opaque sparse–dense boundaries** (`cuSPARSE` SpMM ↔ global attention ↔ `LayerNorm`) plus activation VRAM—not lack of Tensor Core FLOPs.
2. **Per-Layer Amdahl Wall of Standalone SpMM:** On sparse `ogbn-arxiv` (avg deg 13.7), bare SpMM is roughly a third of a compiled `DIFFormer-s` layer (`~1.09 ms` out of `~3.35 ms`). Accelerating SpMM alone hits a tight **per-layer** ceiling unless the surrounding HBM round-trips are fused away too. *(On dense `reddit`, avg deg 492, SpMM dominates directly.)*
3. **Activation Memory & New Full-Batch Capability:** On `ogbn-products`, official `DIFFormer`/`SGFormer`/`Polynormer` repos use mini-batching on 80 GB GPUs (4L/1H `DIFFormer-s` fits full-batch on a 140 GB H200 at `92.4 GB` eager `amp_bf16`, and `~55–63 GB` **projected** under `torch.compile` min-cut). Because the local SpMM branch ($A \cdot V$) enters linearly and global attention compresses into a 128 KB $O(D^2)$ summary (`KV`), backward never needs forward `gcn_out`:
   - *At 4L/1H:* Matches PyTorch selective activation checkpointing VRAM (`~24–31 GB` **projected**) **without** the recomputation slowdown.
   - *At 8L/1H (`~105 GB` **projected**) or 4L/4H (`~150+ GB` **projected**):* Unlocks **full-batch `ogbn-products` training** where compiled PyTorch OOMs—testing whether full-batch beats official mini-batch accuracy.
4. **Generality via Normalization Co-Design (`BatchNorm` vs. `LayerNorm`):** `BatchNorm1d` (in `SGFormer` GCN and default `Polynormer`) requires whole-graph statistics across all $N$ nodes right after SpMM, blocking single-pass fusion. Rather than changing published models without evidence, we will run an **accuracy experiment** replacing `BatchNorm1d` with `LayerNorm` on `ogbn-arxiv` and `ogbn-products`:
   - If accuracy holds → normalization-for-fusibility becomes a genuine co-design contribution covering **3 models**.
   - If accuracy drops → implement and measure a **two-pass BatchNorm** kernel honestly.
5. **Cross-Generation Scaling Hypothesis (`A100 → H100 → H200 → B200`):** Because bandwidth-bound ops scale with HBM bandwidth (`4.0×` A100→B200) while compute-bound ops at wider $D$ scale with Tensor Cores (`7.2×`), we treat generational shift in the non-GEMM share as a **hypothesis to test empirically**—using **`H100` vs. `H200`** (identical SMs, `+43%` HBM3→HBM3e bandwidth) as a clean bandwidth-sensitivity test. *(Note: `WGMMA` is Hopper-only `sm_90a`, while Blackwell uses `tcgen05`; cross-generation runs cover baselines and the portable CUDA C++ kernel.)*

---

## 2. Related Work & Where `hgnn-tc` Fits

| Area | Representative Papers (2024–2026/27) | What They Solve | Why `hgnn-tc` Is Distinct |
|---|---|---|---|
| **Standalone TC / Heterogeneous SpMM** | **Libra** (Shi et al., IEEE 11821460, TCU+CUDA 2D split), **FlashSparse** (PPoPP '25), **Voltrix** (Xia et al., ATC '25, TMA+`mbarrier`), **TileSpMM** (Zeng et al., ICPP '26 Best Paper, 64/16/8 tiles), **AsyncSparse** ('26, TMA+`WGMMA`), **DTC-SpMM** (ASPLOS '24), **Uni-STC** (HPCA '26, new hardware), **VCSR-WGMMA** (NUCAR) | Fast drop-in SpMM/SDDMM for classic GNNs (GCN/DGL). | Crowded space that hits a per-layer Amdahl ceiling on sparse Hybrid GNNs unless fused with the parallel global branch. *(Use tuned/cached cuSPARSE, ICML '26, or Libra/VCSR-WGMMA as fair drop-in baselines.)* |
| **IO-Aware 3S Edge-Softmax Attention** | **Fomina et al.** (ICML '26 Spotlight, SRAM online-softmax CSR), **SpG-Attention** (Ma et al., SC '26), **GALA** (Lenadora et al., OOPSLA '25), **Fused3S**, **DF-GNN** | Fused `SDDMM → Softmax → SpMM` + backward recomputation eliminating $O(\|E\| \cdot H)$ edge OOMs (`GATv2`, `Exphormer`). | Targets 3S edge-softmax attention only—does **not** fuse parallel **SpMM + whole-graph linear attention** (`DIFFormer-s`, `SGFormer`, `Polynormer`). |
| **Sparse Transformer Fusion** | **STOF** (PPoPP '26, `arXiv:2506.06095`) | Dynamic row/block kernels + two-stage fusion compilation templates for **sparse-masked MHA inference** on GPU. | Inference-only sparse-masked MHA; does **not** handle full forward+backward training or parallel SpMM + dense linear attention. |
| **Distributed / Approximate GTs** | **TorchGT** (Zhang et al., SC '24), **Lin et al.** (DAC '26, `arXiv:2604.16715`, `GP-AG`/`GP-A2A`), **BudgetGT** ('26) | Multi-GPU graph parallelism and/or approximate attention (dual-interleaved, random-walk budgets). | Multi-GPU sharding and/or lossy approximations; not lossless single-GPU kernel fusion. |
| **LLM Linear Attention** | **FlashAttention 1–3**, **FlashLinearAttention (FLA)** | Dense quadratic or **1D causal** sequence attention. | Graph linear attention is non-causal (whole-graph) and coupled in parallel with irregular SpMM sharing `V`. |
| **Memory-Saving GNNs & PyTorch Baselines** | **MaxK-GNN** (ASPLOS '24), **EXACT**, **RevGNN**, **SAR**, Apex `memory_efficient` LN, **selective `torch.utils.checkpoint`** | Lossy sparsity/compression, reversible models, distributed rematerialization, or PyTorch checkpointing. | Either lossy, modifies architecture, or (selective checkpointing) trades extra compute for memory. *(Selective checkpointing + memory-efficient LN is a mandatory baseline.)* |

*Watchlist:* Check **PPoPP '27**, **HPCA '27**, and **ASPLOS '27** camera-ready lists in Jan–Feb 2027 as proceedings publish.

---

## 3. Experimental Methodology & Fair Baselines

### Anchor Graphs (All Verified Symmetric `int32` CSR)
| Graph | Nodes ($N$) | Edges ($E$) | Avg Deg | Regime |
|---|---:|---:|---:|---|
| `ogbn-arxiv` | 169,343 | 2.32M | 13.7 | Sparse, L2-adjacent, boundary-tax heavy |
| `reddit` | 232,965 | 114.6M | 492.0 | Dense, hub-skewed, SpMM-dominated |
| `ogbn-products` | 2,449,029 | 123.7M | 50.5 | Pure HBM3e streaming & VRAM stress test |

### Models & Baselines
- **Models (Official Math, $D=256$):** `DIFFormer-s` (4L, 1H, shared `V`, `LayerNorm`), `SGFormer` (3L `BatchNorm1d` GCN ‖ 1L global attn), `Polynormer-GCN` (7L `BatchNorm1d` GCN + `LN(h*x)` → 2L global), `Polynormer-GAT` (7L GAT → 2L global), `Exphormer` (4L, 4H local + expander + 4 virtual nodes).
  - *Config note:* Match official per-dataset `graph_weight` for accuracy runs (`DIFFormer` defaults to plain sum `graph_weight=-1` and tunes `0.8`; `SGFormer` PyG defaults to `0.5` and OGB scripts tune `{0.5, 0.8}`).
- **Optimization Rungs:** `0` = eager PyG COO `FP32`; `1` = prebuilt CSR + `amp_bf16`/`bf16`; `2` = `torch.compile(max-autotune)` + CUDA Graphs + `amp_bf16`/`bf16`.
- **Strong Kernel-Paper Baselines (Give PyTorch the Same Easy Wins):**
  1. Combined QKV linear (`Linear(D, 3*D)`, boosting GEMM AI from `128 → 192 FLOP/Byte`)
  2. `AdamW(fused=True)`
  3. Cached/tuned `cuSPARSE` (`ALG2`/`ALG3`) and Fomina et al. (ICML '26) drop-in SpMM
  4. Selective activation checkpointing (recompute QKV, never save `gcn_out`) + memory-efficient `LayerNorm`
- **Measurement Protocol & Fixes:**
  - Separate `bench` (`torch.cuda.Event`, 20 warmup + 50 timed) and `nsys` (`--cuda-graph-trace=node`) runs; precomputed integer `train_idx`.
  - **Per-Layer Accounting Fix:** Isolated single-layer microbenchmarks suffer ±10% CUDA Graph input-copy overhead (`~0.04 ms` per 87 MB copy) and lose cross-layer fusion. Replace with **`per_layer_cost = (step_8L − step_4L) / 4`** on the real compiled model, split using real `nsys` kernel groups, passing `layers × per_layer + rest == step_time` for every precision.
  - **Auto-Generated Tables:** Generate all doc tables directly from JSONL/CSV outputs via script to prevent transcription mismatches.
  - **Rung-2 VRAM Note:** `reset_peak_memory_stats()` after warmup misses static CUDA Graph pool allocations in `peak_vram_gb`; use `peak_reserved_gb` (or record peak before reset) for Rung-2 VRAM.

---

## 4. Phase 1 H200 Smoke Results (`Job 12837745`) & Analytical Roofline

All 3 graphs passed CSR symmetry verification, `csr_spmm` passed FP32/BF16 parity with **0 graph breaks**, and `nsys` recorded **0.00% unclassified GPU kernels**.

### 4.1 `DIFFormer-s` on `ogbn-arxiv` (Rung 2 Compiled, Measured)
- **`bench` Step Time:** `amp_bf16` = `14.63 ms` (`4.89 ms` fwd) · pure `bf16` = `14.41 ms` (`4.76 ms` fwd) — only a `1.5%` precision gap.
- **`nsys` Audit (`amp_bf16` Rung 2, `--cuda-graph-trace=node`):** `15.11 ms` wall, `14.41 ms` GPU active, `0.70 ms` (`4.64%`) host gap, `0.00%` unclassified. GPU split: `24.7%` dense GEMMs · `30.2%` `cuSPARSE` SpMM · `45.1%` elementwise/norm/reductions.

### 4.2 Preliminary Single-Layer Microbenchmark (`ogbn-arxiv`, $D=256$, Measured)
*Caveat: Isolated-layer timing includes ~0.04 ms/tensor CUDA Graph buffer copies (`4 × 3.67 = 14.68 ms > 14.63 ms` full step, and compiled `spmm` `1.09 ms` > eager `0.95 ms`). Treat as directional (~±10%) until replaced by `(8L − 4L) / 4`.*

| Model | Rung | Precision | Layer | Bare SpMM | Projections | Remainder (`%`) |
|---|---|---|---:|---:|---:|---:|
| **`DIFFormer-s`** (4L) | 1 (eager) | `amp_bf16` | `9.72 ms` | `0.95 ms` | `1.15 ms` | `7.62 ms` (78%) |
| **`DIFFormer-s`** (4L) | 1 (eager) | `bf16` | `9.03 ms` | `0.95 ms` | `0.93 ms` | `7.15 ms` (79%) |
| **`DIFFormer-s`** (4L) | 2 (compiled) | `amp_bf16` | `3.67 ms` *(2.65× vs. R1)* | `1.08 ms` | `1.05 ms` | `1.54 ms` (42%) |
| **`DIFFormer-s`** (4L) | 2 (compiled) | `bf16` | `3.35 ms` *(2.70× vs. R1)* | `1.09 ms` | `0.88 ms` | `1.38 ms` (41%) |
| `Polynormer-GCN` (7L) | 2 (compiled) | `bf16` | `2.48 ms` | `1.09 ms` | `0.86 ms` | `0.53 ms` (21%) |
| `SGFormer` (3L GCN) | 2 (compiled) | `bf16` | `1.77 ms` | `1.09 ms` | `0.37 ms` | `0.31 ms` (18%) |

### 4.3 Analytical Byte & FLOP Roofline Model (Replacing the Heuristic "Fusion Ceiling")
Dividing `layer / (spmm + proj)` is **not** a true roofline ceiling: it omits backward QKV recomputation and the second backward reduction pass (`dKV`, norm gradients), while treating current bandwidth-limited GEMMs (~40% of peak) as fixed.

For one **fused `DIFFormerLayer` (forward + backward)** on `ogbn-arxiv` ($N = 169\text{K}, D = 256, \text{BF16}$):
- **Compute floor:** ~19 GEMM equivalents of size $2ND^2$ (including backward QKV recomputation) ≈ **420 GFLOP** → **~0.42 ms** at H200 BF16 peak.
- **HBM traffic floor:** Reading/writing `h`, `A_csr`, fused `Q/K/V` passes, pre-dropout `LN(y)`, and gradients across 2 forward + 2 backward passes ≈ **~2.0 GB** → **~0.42–0.50 ms** at 4.1–4.8 TB/s HBM3e.
- **Implication:** The true physics lower bound is **~0.5 ms/layer** vs. **3.35 ms/layer** today—meaning headroom may exceed `1.70×` once GEMMs, SpMM, and epilogues are co-designed. We will formalize this exact byte/FLOP model and validate it against empirical STREAM/Gather calibration + `H100→H200` scaling (and `ncu` DRAM byte counters if an unlocked GPU becomes available).

### 4.4 `ogbn-products` VRAM Gate (`D=256`, H200 140 GB)
- **Measured (Rung 1 Eager `amp_bf16`, 1H):** `DIFFormer-s` `817 ms/step`, `92.4 GB` alloc (`98.6 GB` res); `SGFormer` `373 ms/step`, `57.8 GB`; `Polynormer-GCN` `917 ms/step`, `122.5 GB`; unfused `Polynormer-GAT` and `Exphormer` **OOM on 140 GB H200**.
- **Projected `DIFFormer-s` VRAM Audit** *(from `saved_tensors_hooks` + `aot_eager` min-cut at $N=10\text{K}$, scaled to $2.45\text{M}$; awaiting real H200 Rung-2 confirmation in `h200_phase1.sbatch`)*:
  - Fixing eager `vector_norm` (`dtype=torch.float32`, no full FP32 copy): eager drops to **`78.3 GB` (`amp_bf16`, projected)** / **`53.5 GB` (`bf16`, projected)**.
  - **`torch.compile` min-cut (4L/1H, projected):** **`~63 GB` (`amp_bf16`) / `~55 GB` (`bf16`)** — fits on 80 GB H100.
  - **`torch.utils.checkpoint` (4L/1H `bf16`, projected):** **`~31 GB`** (re-runs SpMM in backward).
  - **Compiled OOM regimes (`bf16`, projected):** **`8L/1H` (`~105 GB` → OOMs on 80 GB H100)** and **`4L/4H` (`~150+ GB` → OOMs on 140 GB H200)** vs. **`~24–28 GB` (4L/1H)** / **`~35–45 GB` (8L/1H or 4L/4H)** with zero-SpMM-recomputation fusion.

---

## 5. Phase 2 Kernel Design (`DIFFormerLayer` — For Paper 2: PPoPP '28)

Build primarily in **CUDA C++** (wired as a `torch.library` C++ extension) in two clean stages—first a **portable CUDA C++ implementation** (runs on `A100`/`H100`/`H200`/`B200` to verify backward math, VRAM, and the byte model quickly), then **Hopper `WGMMA`/`TMA` PTX specialization (`sm_90a`)** for the SpMM inner loop:
1. **Pass 1 (Fused QKV + Global Summaries):** Single `Linear(D, 3*D)` (`192 FLOP/Byte`) + fused reductions for `||Q||_2`, `||K||_2`, `k_mean`, `v_mean`, and `KV = (K^T V)/N` (128 KB).
2. **Pass 2 (Fused Local SpMM + Global Attention + Epilogue):** SpMM (`A @ V`) fused in-register with global attention `(Q·KV + v_mean)/(Q·k_mean + 1)`, branch blend, residual add, `LayerNorm`, and `Dropout` — writing only the final layer output (and pre-dropout `LN(y)` for backward).
3. **Two-Pass Zero-SpMM-Recomputation Backward:**
   - **Dropout-after-LayerNorm constraint:** Because `Dropout` zeroes dropped entries after `LayerNorm`, backward **cannot** invert `LayerNorm` from post-dropout output. Save **pre-dropout `LN(y)`** (or `y`) + `rstd` and regenerate the dropout mask from its Philox RNG seed. The PyTorch reference (`src/hgnn_tc/ops/difformer_stack.py`) saves the pre-affine normalized output (`x_hat`) + per-node `spread` (`1/rstd`), since `LN(y)` is recomputed from `x_hat` and the learned scale/shift.
   - Backward Pass 1 computes `LN`/residual/blend gradients + whole-graph reduction gradients (`dKV`, `dk_mean`, `dv_mean`, norm grads) and runs `A^T @ dY` SpMM (never needing forward `gcn_out`).
   - Backward Pass 2 finishes `dQ`, `dK`, `dV` and weight gradients (with optional QKV recomputation vs. saving traded against VRAM).

---

## 6. Execution Checklist

### Track A — Characterization Paper (**IISWC '27**, ~May 2027)
- [ ] Finish running `h200_phase1.sbatch` (`ogbn-arxiv`, `reddit`, `ogbn-products`) and write a script to auto-generate all doc tables from JSONL/CSV.
- [ ] Replace isolated `microbench` with **`(8L − 4L) / 4`** per-layer accounting + real `nsys` phase splits (`Forward` / `Backward` / `Optimizer`), passing additive closure for every precision.
- [ ] Add `calibrate_gpu.py` (empirical STREAM Copy, Random-Gather L2-cliff, GNN-shape BF16 GEMM, launch floor) + analytical HBM byte/FLOP roofline model.
- [ ] Add strong baselines: combined `W_qkv`, `AdamW(fused=True)`, tuned/cached `cuSPARSE`, selective checkpointing + memory-efficient `LayerNorm`.
- [ ] Run **`BatchNorm` vs. `LayerNorm` accuracy ablation** on `SGFormer` and `Polynormer` (`ogbn-arxiv` & `ogbn-products`).
- [ ] Run controlled cross-generation baseline sweep across **A100, H100, H200 (Explorer), and B200 (AICR)** (testing the `H100→H200` bandwidth scaling and generational hypothesis).

### Track B — Fused Kernel Paper (**PPoPP '28**, ~Aug 2027)
- [ ] **PyTorch reference for the kernel** (`src/hgnn_tc/ops/difformer_stack.py`): unfused, blockwise version used to check the backward math and later the CUDA kernel's outputs.
  - [x] Forward: blockwise global attention, SpMM and full layer, matching `DIFFormerS.forward_layer` (FP32, CPU, small random graph, dropout off)
  - [x] `LayerNorm` forward/backward from saved `x_hat` + `spread`
  - [ ] Backward through branch blend, SpMM and global attention
  - [ ] Full 4-layer stack with seeded dropout replay
  - [ ] On/off switch in the model, then `ogbn-products` VRAM measurement
- [ ] Implement fused forward + two-pass zero-SpMM-recomputation backward `DIFFormerLayer` in **portable CUDA C++** (`cp.async` + warp-shuffle `LayerNorm` + Philox `Dropout` via `torch.library` C++ extension); verify exact parity and byte-model predictions.
- [ ] Validate new capability: train full-batch **8L/1H** and **4L/4H** `DIFFormer-s` on `ogbn-products` and compare accuracy vs. official mini-batch training.
- [ ] Specialize the Pass-2 forward & Backward-Pass-1 SpMM inner loops with **Hopper `WGMMA`/`TMA` PTX** (compact `col_ids` + hub adaptive segmentation), verified via `nvcc --ptxas-options=-v` and `cuobjdump -sass`; generalize to `H=4`, `D ∈ {128, 256, 512}`, and `SGFormer`/`Polynormer` (LN or 2-pass BN per accuracy results).
