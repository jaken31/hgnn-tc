#!/bin/bash
#SBATCH --job-name=hgnn_h200_p1
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
mkdir -p logs results/bench results/nsys \
  /scratch/$USER/inductor_cache_${SLURM_ARRAY_TASK_ID} \
  /scratch/$USER/triton_cache_${SLURM_ARRAY_TASK_ID}

export CUDA_MODULE_LOADING=EAGER
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export GRAPH_CACHE_DIR=/scratch/$USER/graph_cache
export TORCHINDUCTOR_CACHE_DIR=/scratch/$USER/inductor_cache_${SLURM_ARRAY_TASK_ID}
export TRITON_CACHE_DIR=/scratch/$USER/triton_cache_${SLURM_ARRAY_TASK_ID}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PATH="$HOME/.local/bin:$PATH"

module purge
module load explorer
module load cuda/12.8.0

GRAPHS=(ogbn-arxiv reddit ogbn-products)
GRAPH=${GRAPHS[$SLURM_ARRAY_TASK_ID]}
MODELS=(difformer_s sgformer polynormer_gcn polynormer_gat exphormer)
OPT_LEVELS=(0 1 2)

BENCH_OUT="results/bench/${GRAPH}.jsonl"
rm -f "$BENCH_OUT"

for MODEL in "${MODELS[@]}"; do
  for LVL in "${OPT_LEVELS[@]}"; do
    TAG="${GRAPH}_${MODEL}_r${LVL}"
    echo ">>> [$TAG] Pass 1: Unperturbed bench (20 warmup + 50 timed)"
    uv run python -m hgnn_tc.bench.run_profile \
      --graph "$GRAPH" --model "$MODEL" --opt-level "$LVL" \
      --mode bench --warmup 20 --steps 50 --out "$BENCH_OUT"

    if grep -q "\"tag\": \"$TAG\".*\"status\": \"OOM\"" "$BENCH_OUT"; then
      echo ">>> [$TAG] Skipping nsys (OOM recorded in bench)"
      continue
    fi

    echo ">>> [$TAG] Pass 2: nsys CUDA+NVTX trace"
    nsys profile \
      --sample=none --cpuctxsw=none \
      --trace=cuda,nvtx \
      --cuda-graph-trace=node \
      --capture-range=cudaProfilerApi --capture-range-end=stop \
      --force-overwrite=true \
      -o "results/nsys/${TAG}" \
      uv run python -m hgnn_tc.bench.run_profile \
        --graph "$GRAPH" --model "$MODEL" --opt-level "$LVL" \
        --mode nsys --warmup 20 --steps 50

    nsys export --type=sqlite --force-overwrite=true \
      -o "results/nsys/${TAG}.sqlite" "results/nsys/${TAG}.nsys-rep"
  done
done

echo ">>> [$GRAPH] Aggregating bench + nsys SQLite -> CSV"
uv run python -m hgnn_tc.analysis.parse_nsys \
  --bench-jsonl "$BENCH_OUT" \
  --nsys-dir results/nsys \
  --out-csv "results/bench/summary_${GRAPH}.csv" \
  --audit
