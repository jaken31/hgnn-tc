#!/bin/bash
#SBATCH --job-name=hgnn_h200_smoke
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=96G
#SBATCH --time=00:15:00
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

# 1) Pre-build & cache all 3 anchor graphs once on /scratch
uv run python -m hgnn_tc.data.graphs --build-all --cache-dir "$GRAPH_CACHE_DIR"

# 2) Verify BF16 csr_spmm + fullgraph max-autotune on H200
TORCH_LOGS="graph_breaks" uv run python -m hgnn_tc.ops.csr_spmm

# 3) Verify nsys user-space trace + SQLite kernel audit on ogbn-arxiv DIFFormer-s (opt-level 2)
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

# 4) Early ogbn-products VRAM gate (opt-level 1 BF16) across all 5 models
rm -f results/bench/smoke_vram.jsonl
for MODEL in difformer_s sgformer polynormer_gcn polynormer_gat exphormer; do
  echo "=== VRAM GATE: ogbn-products / $MODEL / opt-level 1 ==="
  uv run python -m hgnn_tc.bench.run_profile \
    --graph ogbn-products --model "$MODEL" --opt-level 1 --mode bench \
    --warmup 5 --steps 10 --out results/bench/smoke_vram.jsonl
done
