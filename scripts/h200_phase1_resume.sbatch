#!/bin/bash
#SBATCH --job-name=hgnn_h200_p1_resume
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
mkdir -p logs results/bench results/nsys \
  /scratch/$USER/inductor_cache_0 /scratch/$USER/triton_cache_0 \
  /scratch/$USER/inductor_cache_2 /scratch/$USER/triton_cache_2

export CUDA_MODULE_LOADING=EAGER
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export GRAPH_CACHE_DIR=/scratch/$USER/graph_cache
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PATH="$HOME/.local/bin:$PATH"

module purge
module load explorer
module load cuda/12.8.0

has_tag() {
  local file="$1"
  local tag="$2"
  [ -f "$file" ] && grep -q "\"tag\": \"${tag}\"" "$file"
}

# ---------------------------------------------------------------------------
# 1) Finish ogbn-arxiv tail (1 remaining microbench + parse_nsys aggregation)
# ---------------------------------------------------------------------------
export TORCHINDUCTOR_CACHE_DIR=/scratch/$USER/inductor_cache_0
export TRITON_CACHE_DIR=/scratch/$USER/triton_cache_0

ARXIV_BENCH="results/bench/ogbn-arxiv.jsonl"
ARXIV_MICRO="results/bench/microbench_ogbn-arxiv.jsonl"
TAG="ogbn-arxiv_polynormer_gcn_r2_bf16"

if ! has_tag "$ARXIV_MICRO" "$TAG"; then
  echo ">>> [$TAG] Microbench (20 warmup + 50 timed)"
  uv run python -m hgnn_tc.bench.run_profile \
    --graph ogbn-arxiv --model polynormer_gcn --opt-level 2 \
    --mode microbench --precision bf16 \
    --warmup 20 --steps 50 --out "$ARXIV_MICRO"
else
  echo ">>> [$TAG] Microbench already present, skipping"
fi

echo ">>> [ogbn-arxiv] Aggregating bench + nsys SQLite -> CSV"
uv run python -m hgnn_tc.analysis.parse_nsys \
  --bench-jsonl "$ARXIV_BENCH" \
  --nsys-dir results/nsys \
  --out-csv results/bench/summary_ogbn-arxiv.csv \
  --audit

# ---------------------------------------------------------------------------
# 2) Finish ogbn-products tail (last bf16 bench+nsys + 12 microbenches + parse)
# ---------------------------------------------------------------------------
export TORCHINDUCTOR_CACHE_DIR=/scratch/$USER/inductor_cache_2
export TRITON_CACHE_DIR=/scratch/$USER/triton_cache_2

PROD_BENCH="results/bench/ogbn-products.jsonl"
PROD_MICRO="results/bench/microbench_ogbn-products.jsonl"
TAG="ogbn-products_polynormer_gcn_r2_bf16"

if ! has_tag "$PROD_BENCH" "$TAG"; then
  echo ">>> [$TAG] Pass 1: Pure-BF16 bench (20 warmup + 50 timed)"
  uv run python -m hgnn_tc.bench.run_profile \
    --graph ogbn-products --model polynormer_gcn --opt-level 2 \
    --mode bench --precision bf16 --warmup 20 --steps 50 --out "$PROD_BENCH"
else
  echo ">>> [$TAG] Pass 1 bench already present, skipping"
fi

if grep -q "\"tag\": \"$TAG\".*\"status\": \"OOM\"" "$PROD_BENCH"; then
  echo ">>> [$TAG] Skipping nsys (OOM recorded in bench)"
elif [ ! -f "results/nsys/${TAG}.sqlite" ]; then
  echo ">>> [$TAG] Pass 2: Pure-BF16 nsys CUDA+NVTX trace"
  nsys profile \
    --sample=none --cpuctxsw=none \
    --trace=cuda,nvtx \
    --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite=true \
    -o "results/nsys/${TAG}" \
    uv run python -m hgnn_tc.bench.run_profile \
      --graph ogbn-products --model polynormer_gcn --opt-level 2 \
      --mode nsys --precision bf16 --warmup 20 --steps 50

  nsys export --type=sqlite --force-overwrite=true \
    -o "results/nsys/${TAG}.sqlite" "results/nsys/${TAG}.nsys-rep"
else
  echo ">>> [$TAG] SQLite trace already present, skipping nsys"
fi

CSR_MODELS=(difformer_s sgformer polynormer_gcn)
for MODEL in "${CSR_MODELS[@]}"; do
  for LVL in 1 2; do
    for PREC in amp_bf16 bf16; do
      MTAG="ogbn-products_${MODEL}_r${LVL}_${PREC}"
      if ! has_tag "$PROD_MICRO" "$MTAG"; then
        echo ">>> [$MTAG] Microbench (20 warmup + 50 timed)"
        uv run python -m hgnn_tc.bench.run_profile \
          --graph ogbn-products --model "$MODEL" --opt-level "$LVL" \
          --mode microbench --precision "$PREC" \
          --warmup 20 --steps 50 --out "$PROD_MICRO"
      else
        echo ">>> [$MTAG] Microbench already present, skipping"
      fi
    done
  done
done

echo ">>> [ogbn-products] Aggregating bench + nsys SQLite -> CSV"
uv run python -m hgnn_tc.analysis.parse_nsys \
  --bench-jsonl "$PROD_BENCH" \
  --nsys-dir results/nsys \
  --out-csv results/bench/summary_ogbn-products.csv \
  --audit
