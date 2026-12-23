from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import pandas as pd

# Check SPARSE first so cusparse* never gets swallowed by a generic gemm regex
SPARSE_0TC_RE = re.compile(
    r"(cusparse|csrmm|spmm|sddmm|scatter|gather|segment_csr|index_add|index_select|index_put|csr_spmm|index_elementwise|indexFuncLargeIndex|indexFuncSmallIndex)",
    re.I,
)
DENSE_TC_RE = re.compile(
    r"(nvjet|cutlass|cublas|xmma|wgmma|gemm|gemv|splitkreduce|triton_tem_fused.*mm)",
    re.I,
)
ELEM_NORM_OPT_RE = re.compile(
    r"(elementwise|layer_norm|batch_norm|softmax|reduce_kernel|DeviceReduce|triton_poi_|triton_red_|triton_per_|adam|multi_tensor|catarray|copy|fill|dropout|rng|philox|nll_loss|cross_entropy|radix_sort|scan|GammaBetaBackward|VectorizedLayerNorm|indexing_backward|RadixSort)",
    re.I,
)


def classify_kernel(name: str) -> str:
    if SPARSE_0TC_RE.search(name):
        return "sparse_0tc"
    if DENSE_TC_RE.search(name):
        return "dense_tc"
    if ELEM_NORM_OPT_RE.search(name):
        return "elem_norm_opt"
    return "unclassified"


def merged_active_ns(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    intervals.sort()
    cur_s, cur_e = intervals[0]
    total = 0
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)


def parse_sqlite(sqlite_path: Path, audit: bool = False) -> dict[str, float]:
    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()

    # 1. Pull outer step_i NVTX windows
    steps = cur.execute(
        """
        SELECT n.start, n.end, COALESCE(n.text, s.value) AS label
        FROM NVTX_EVENTS n
        LEFT JOIN StringIds s ON n.textId = s.id
        WHERE n.end > n.start AND COALESCE(n.text, s.value) LIKE 'step_%'
        ORDER BY n.start
        """
    ).fetchall()

    if len(steps) < 3:
        raise RuntimeError(f"Expected >=3 step_* NVTX ranges in {sqlite_path}, found {len(steps)}")

    # Use interior steady-state steps [1 .. S-2] to avoid capture start/stop edge effects
    interior = steps[1:-1]
    win_cpu_start = interior[0][0]
    win_cpu_end = interior[-1][1]
    num_steps = len(interior)

    # 2. Fetch GPU kernels whose CPU launch fell inside the interior window
    rows = cur.execute(
        """
        SELECT k.start, k.end, COALESCE(s.value, '') AS kname
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId = r.correlationId
        LEFT JOIN StringIds s ON k.demangledName = s.id
        WHERE r.start >= ? AND r.start <= ?
        """,
        (win_cpu_start, win_cpu_end),
    ).fetchall()
    conn.close()

    if not rows:
        raise RuntimeError(f"No GPU kernels found in interior window of {sqlite_path}")

    intervals = [(s, e) for s, e, _ in rows]
    gpu_min = min(s for s, _ in intervals)
    gpu_max = max(e for _, e in intervals)

    # Steady-state amortized wall time across the interior window
    wall_span_ns = max(win_cpu_end, gpu_max) - min(win_cpu_start, gpu_min)
    wall_ms = (wall_span_ns / 1e6) / num_steps
    active_ms = (merged_active_ns(intervals) / 1e6) / num_steps
    host_gap_ms = max(0.0, wall_ms - active_ms)

    bucket_ns: dict[str, int] = defaultdict(int)
    unclassified_by_name: dict[str, int] = defaultdict(int)
    for s, e, kname in rows:
        dur = e - s
        b = classify_kernel(kname)
        bucket_ns[b] += dur
        if b == "unclassified":
            unclassified_by_name[kname] += dur

    raw_sum_ms = sum(bucket_ns.values()) / 1e6 / num_steps
    # Scale slightly if multi-stream kernels overlapped so buckets + host_gap sum to 100% of wall_ms
    overlap_scale = (active_ms / raw_sum_ms) if raw_sum_ms > 0 else 1.0

    dense_ms = (bucket_ns["dense_tc"] / 1e6 / num_steps) * overlap_scale
    sparse_ms = (bucket_ns["sparse_0tc"] / 1e6 / num_steps) * overlap_scale
    elem_ms = (bucket_ns["elem_norm_opt"] / 1e6 / num_steps) * overlap_scale
    uncl_ms = (bucket_ns["unclassified"] / 1e6 / num_steps) * overlap_scale

    pct_uncl_gpu = (uncl_ms / active_ms * 100.0) if active_ms > 0 else 0.0
    if audit or pct_uncl_gpu >= 1.0:
        print(f"[audit] {sqlite_path.name}: wall={wall_ms:.3f}ms active={active_ms:.3f}ms "
              f"host_gap={host_gap_ms:.3f}ms unclassified_gpu={pct_uncl_gpu:.2f}%")
        for kname, dur_ns in sorted(unclassified_by_name.items(), key=lambda kv: -kv[1])[:10]:
            print(f"  [unclassified] {dur_ns / 1e6 / num_steps:.4f} ms/step : {kname[:120]}")

    return {
        "nsys_wall_ms": round(wall_ms, 4),
        "gpu_active_ms": round(active_ms, 4),
        "host_gap_ms": round(host_gap_ms, 4),
        "pct_dense_tc_wall": round(dense_ms / wall_ms * 100.0, 2),
        "pct_sparse_0tc_wall": round(sparse_ms / wall_ms * 100.0, 2),
        "pct_elem_norm_opt_wall": round(elem_ms / wall_ms * 100.0, 2),
        "pct_host_gap_wall": round(host_gap_ms / wall_ms * 100.0, 2),
        "pct_unclassified_wall": round(uncl_ms / wall_ms * 100.0, 2),
        "pct_dense_tc_gpu": round(dense_ms / active_ms * 100.0, 2),
        "pct_sparse_0tc_gpu": round(sparse_ms / active_ms * 100.0, 2),
        "pct_elem_norm_opt_gpu": round(elem_ms / active_ms * 100.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 5-metric breakdown from nsys SQLite.")
    parser.add_argument("--sqlite", type=Path, default=None, help="Audit a single .sqlite trace")
    parser.add_argument("--bench-jsonl", type=Path, default=None, help="Join bench JSONL with nsys dir")
    parser.add_argument("--nsys-dir", type=Path, default=Path("results/nsys"))
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()

    if args.sqlite is not None:
        res = parse_sqlite(args.sqlite, audit=True)
        print(json.dumps(res, indent=2))
        return

    assert args.bench_jsonl is not None
    rows = []
    with args.bench_jsonl.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("status") == "OK":
                sq = args.nsys_dir / f"{rec['tag']}.sqlite"
                if sq.exists():
                    rec.update(parse_sqlite(sq, audit=args.audit))
            rows.append(rec)

    df = pd.DataFrame(rows)
    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv, index=False)
        print(f"Wrote {len(df)} rows -> {args.out_csv}")
    else:
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
