#!/bin/bash
#SBATCH --job-name=hgnn_h200_smoke
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=60G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
mkdir -p logs results/bench results/nsys \
  /scratch/$USER/graph_cache /scratch/$USER/inductor_cache /scratch/$USER/triton_cache

export CUDA_MODULE_LOADING=EAGER
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export GRAPH_CACHE_DIR=/scratch/$USER/graph_cache
export TORCHINDUCTOR_CACHE_DIR=/scratch/$USER/inductor_cache
export TRITON_CACHE_DIR=/scratch/$USER/triton_cache
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PATH="$HOME/.local/bin:$PATH"

module purge
module load explorer
module load cuda/12.8.0

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nsys --version

# 1) Pre-build & verify all 3 anchor graphs (incl. CSR symmetry check) on /scratch
uv run python -m hgnn_tc.data.graphs --build-all --cache-dir "$GRAPH_CACHE_DIR"

# 2) Verify BF16 csr_spmm + fullgraph max-autotune on H200
TORCH_LOGS="graph_breaks" uv run python -m hgnn_tc.ops.csr_spmm

# 3) Verify bench (amp_bf16 vs pure bf16), nsys trace (LD_PRELOAD fix + train_idx), and SQLite audit
rm -f results/bench/smoke_bench.jsonl
for PREC in amp_bf16 bf16; do
  echo "=== BENCH SMOKE: ogbn-arxiv / difformer_s / opt-level 2 / $PREC ==="
  uv run python -m hgnn_tc.bench.run_profile \
    --graph ogbn-arxiv --model difformer_s --opt-level 2 \
    --mode bench --precision "$PREC" --warmup 20 --steps 50 \
    --out results/bench/smoke_bench.jsonl
done

nsys profile \
  --sample=none --cpuctxsw=none \
  --trace=cuda,nvtx \
  --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --force-overwrite=true \
  -o results/nsys/smoke_arxiv_difformer_r2 \
  uv run python -m hgnn_tc.bench.run_profile \
    --graph ogbn-arxiv --model difformer_s --opt-level 2 --mode nsys --warmup 20 --steps 50

nsys export --type=sqlite --force-overwrite=true \
  -o results/nsys/smoke_arxiv_difformer_r2.sqlite \
  results/nsys/smoke_arxiv_difformer_r2.nsys-rep

uv run python -m hgnn_tc.analysis.parse_nsys \
  --sqlite results/nsys/smoke_arxiv_difformer_r2.sqlite --audit

# 4) Verify single-layer microbench (fusion_ceiling) across all 3 CSR models (amp_bf16 + pure bf16)
rm -f results/bench/smoke_microbench.jsonl
for MODEL in difformer_s sgformer polynormer_gcn; do
  for LVL in 1 2; do
    for PREC in amp_bf16 bf16; do
      echo "=== MICROBENCH: ogbn-arxiv / $MODEL / opt-level $LVL / $PREC ==="
      uv run python -m hgnn_tc.bench.run_profile \
        --graph ogbn-arxiv --model "$MODEL" --opt-level "$LVL" \
        --mode microbench --precision "$PREC" \
        --warmup 20 --steps 50 --out results/bench/smoke_microbench.jsonl
    done
  done
done

# 5) Early ogbn-products VRAM gate (opt-level 1, amp_bf16) across all 5 models
rm -f results/bench/smoke_vram.jsonl
for MODEL in difformer_s sgformer polynormer_gcn polynormer_gat exphormer; do
  echo "=== VRAM GATE: ogbn-products / $MODEL / opt-level 1 ==="
  uv run python -m hgnn_tc.bench.run_profile \
    --graph ogbn-products --model "$MODEL" --opt-level 1 --mode bench \
    --warmup 5 --steps 10 --out results/bench/smoke_vram.jsonl
done
