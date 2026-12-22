from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hgnn_tc.data.graphs import ANCHOR_GRAPHS, load_graph, repr_kind_for
from hgnn_tc.models import MODEL_NAMES, build_model, extract_graph_args
from hgnn_tc.models.common import nvtx_range


def _percentile(vals: list[float], q: float) -> float:
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    train_idx: torch.Tensor,
    graph_args: tuple[torch.Tensor, ...],
    use_bf16: bool,
    opt_level: int,
    step_name: str | None = None,
) -> None:
    if opt_level == 2:
        torch.compiler.cudagraph_mark_step_begin()

    tag = step_name is not None
    with nvtx_range(step_name or "", enabled=tag):
        with nvtx_range("Forward", enabled=tag):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x, *graph_args)
                loss = F.cross_entropy(logits[train_idx].float(), y[train_idx])

        with nvtx_range("Backward", enabled=tag):
            loss.backward()

        with nvtx_range("Optimizer", enabled=tag):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)


def _fwd_step(
    model: torch.nn.Module,
    x: torch.Tensor,
    graph_args: tuple[torch.Tensor, ...],
    use_bf16: bool,
    opt_level: int,
) -> torch.Tensor:
    if opt_level == 2:
        torch.compiler.cudagraph_mark_step_begin()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        return model(x, *graph_args)

def _run_bench(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    train_idx: torch.Tensor,
    graph_args: tuple[torch.Tensor, ...],
    use_bf16: bool,
    opt_level: int,
    warmup: int,
    steps: int,
) -> dict[str, float]:
    # 1. Full Training Step: warmup (allocates AdamW states + finishes torch.compile autotune)
    for _ in range(warmup):
        _train_step(model, optimizer, x, y, train_idx, graph_args, use_bf16, opt_level)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]

    t0 = time.perf_counter()
    for i in range(steps):
        starts[i].record()
        _train_step(model, optimizer, x, y, train_idx, graph_args, use_bf16, opt_level)
        ends[i].record()
    torch.cuda.synchronize()
    wall_train_ms = (time.perf_counter() - t0) * 1000.0 / steps

    train_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    peak_reserved_gb = torch.cuda.max_memory_reserved() / 1e9

    # 2. Forward-only pass (torch.no_grad)
    for _ in range(warmup):
        _fwd_step(model, x, graph_args, use_bf16, opt_level)
    torch.cuda.synchronize()

    f_starts = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    f_ends = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    for i in range(steps):
        f_starts[i].record()
        _fwd_step(model, x, graph_args, use_bf16, opt_level)
        f_ends[i].record()
    torch.cuda.synchronize()

    fwd_ms = [s.elapsed_time(e) for s, e in zip(f_starts, f_ends)]

    return {
        "fwd_median_ms": round(statistics.median(fwd_ms), 4),
        "fwd_p10_ms": round(_percentile(fwd_ms, 0.10), 4),
        "fwd_p90_ms": round(_percentile(fwd_ms, 0.90), 4),
        "train_median_ms": round(statistics.median(train_ms), 4),
        "train_p10_ms": round(_percentile(train_ms, 0.10), 4),
        "train_p90_ms": round(_percentile(train_ms, 0.90), 4),
        "train_wall_mean_ms": round(wall_train_ms, 4),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "peak_reserved_gb": round(peak_reserved_gb, 3),
    }

def _run_nsys(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    train_idx: torch.Tensor,
    graph_args: tuple[torch.Tensor, ...],
    use_bf16: bool,
    opt_level: int,
    warmup: int,
    steps: int,
) -> None:
    for _ in range(warmup):
        _train_step(model, optimizer, x, y, train_idx, graph_args, use_bf16, opt_level)

    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for i in range(steps):
        _train_step(
            model, optimizer, x, y, train_idx, graph_args, use_bf16, opt_level,
            step_name=f"step_{i}",
        )
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def _run_torchprof(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    graph_args: tuple[torch.Tensor, ...],
    use_bf16: bool,
    opt_level: int,
    warmup: int,
    out_path: Path | None,
) -> None:
    for _ in range(warmup):
        _train_step(model, optimizer, x, y, train_mask, graph_args, use_bf16, opt_level)
    torch.cuda.synchronize()

    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
        for i in range(5):
            _train_step(
                model, optimizer, x, y, train_mask, graph_args, use_bf16, opt_level,
                step_name=f"step_{i}",
            )
        torch.cuda.synchronize()

    table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
    print(table)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(table)

def _bench_fwd_bwd(
    fn,
    x: torch.Tensor,
    params: list[torch.nn.Parameter],
    use_autocast: bool,
    opt_level: int,
    warmup: int,
    steps: int,
) -> float:
    """Time median forward + backward pass (ms) of fn(x)."""
    def _clear_grads() -> None:
        x.grad = None
        for p in params:
            p.grad = None

    # Eager dry run just to infer output shape/dtype for grad_outs
    _clear_grads()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
        sample_out = fn(x)
    outs_tuple = sample_out if isinstance(sample_out, tuple) else (sample_out,)
    grad_outs = tuple(torch.randn_like(t) for t in outs_tuple)
    del sample_out, outs_tuple

    if opt_level == 2:
        fn = torch.compile(fn, mode="max-autotune", dynamic=False)

    def run_once() -> None:
        if opt_level == 2:
            torch.compiler.cudagraph_mark_step_begin()
        _clear_grads()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
            out = fn(x)
        outs = out if isinstance(out, tuple) else (out,)
        torch.autograd.backward(outs, grad_outs)

    for _ in range(warmup):
        run_once()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    for i in range(steps):
        starts[i].record()
        run_once()
        ends[i].record()
    torch.cuda.synchronize()

    _clear_grads()
    times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return round(statistics.median(times), 4)

def _run_microbench(
    model: torch.nn.Module,
    num_nodes: int,
    graph_args: tuple[torch.Tensor, ...],
    model_dtype: torch.dtype,
    data_dtype: torch.dtype,
    use_autocast: bool,
    opt_level: int,
    warmup: int,
    steps: int,
) -> dict[str, object]:
    if opt_level == 0 or not hasattr(model, "microbench_spec"):
        raise ValueError("--mode microbench requires a CSR model at opt_level >= 1")

    device = graph_args[0].device
    spec = model.microbench_spec(graph_args, num_nodes, device, model_dtype)
    params = list(model.parameters())

    h = torch.randn(num_nodes, spec["hidden_dim"], device=device, dtype=model_dtype, requires_grad=True)
    v_spmm = torch.randn(num_nodes, spec["spmm_width"], device=device, dtype=data_dtype, requires_grad=True)

    layer_ms = _bench_fwd_bwd(spec["layer_fn"], h, params, use_autocast, opt_level, warmup, steps)
    spmm_ms = _bench_fwd_bwd(spec["spmm_fn"], v_spmm, [], use_autocast, opt_level, warmup, steps)
    proj_ms = _bench_fwd_bwd(spec["proj_fn"], h, params, use_autocast, opt_level, warmup, steps)

    denom = spmm_ms + proj_ms
    return {
        "layer_name": spec["layer_name"],
        "num_layers": spec["num_layers"],
        "layer_ms": layer_ms,
        "spmm_ms": spmm_ms,
        "proj_ms": proj_ms,
        "fusion_ceiling": round(layer_ms / denom, 3) if denom > 0 else 0.0,
        "est_layers_total_ms": round(spec["num_layers"] * layer_ms, 4),
    }

def _append_jsonl(path: Path | None, record: dict) -> None:
    line = json.dumps(record)
    print(line, flush=True)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(line + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid GNN H200 benchmark & profiler runner.")
    parser.add_argument("--graph", choices=ANCHOR_GRAPHS, required=True)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--opt-level", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--mode", choices=("bench", "nsys", "torchprof", "microbench"), default="bench")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--precision", choices=("auto", "fp32", "amp_bf16", "bf16"), default="auto")
    args = parser.parse_args()

    if os.environ.get("CUDA_MODULE_LOADING") != "EAGER":
        print("[warn] CUDA_MODULE_LOADING is not EAGER; set CUDA_MODULE_LOADING=EAGER for clean runs.", flush=True)
    
    precision = args.precision
    if precision == "auto":
        precision = "fp32" if args.opt_level == 0 else "amp_bf16"

    use_autocast = (precision == "amp_bf16")
    data_dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    model_dtype = torch.bfloat16 if precision == "bf16" else torch.float32


    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda")
    tag = f"{args.graph}_{args.model}_r{args.opt_level}"
    if args.precision != "auto":
         tag = f"{tag}_{precision}"

    base_record = {
        "tag": tag,
        "graph": args.graph,
        "model": args.model,
        "opt_level": args.opt_level,
        "gpu": torch.cuda.get_device_name(0),
        "warmup": args.warmup,
        "steps": args.steps,
        "precision": precision,
        "hidden_dim": args.hidden_dim
    }

    try:
        bundle_cpu = load_graph(args.graph, data_dir=args.data_dir, cache_dir=args.cache_dir)
        kind = repr_kind_for(args.model, args.opt_level)
        bundle = bundle_cpu.to_gpu(device, data_dtype, kind)
        train_idx = bundle.train_mask.nonzero(as_tuple=False).squeeze(1).contiguous()
        del bundle_cpu
        graph_args = extract_graph_args(bundle, args.model, args.opt_level)

        model = build_model(
            args.model,
            in_dim=bundle.num_features,
            out_dim=bundle.num_classes,
            opt_level=args.opt_level,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            num_virtual=bundle.num_virtual,
        ).to(device=device, dtype=model_dtype)
        
        if args.mode == "nsys" and args.opt_level == 2:
            import triton.runtime.build as _triton_build
            _saved_ld_preload = os.environ.pop("LD_PRELOAD", None)
            try:
                 _triton_build.platform_key()
            finally:
                 if _saved_ld_preload is not None:
                     os.environ["LD_PRELOAD"] = _saved_ld_preload
        
        if args.opt_level == 2 and args.mode != "microbench":
            model = torch.compile(model, mode="max-autotune", dynamic=False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        if args.mode == "bench":
            metrics = _run_bench(
                model, optimizer, bundle.x, bundle.y, train_idx,
                graph_args, use_autocast, args.opt_level, args.warmup, args.steps,
            )
            _append_jsonl(args.out, {**base_record, "status": "OK", **metrics})
        elif args.mode == "nsys":
            _run_nsys(
                model, optimizer, bundle.x, bundle.y, train_idx,
                graph_args, use_autocast, args.opt_level, args.warmup, args.steps,
            )
        elif args.mode == "torchprof":
            _run_torchprof(
                model, optimizer, bundle.x, bundle.y, train_idx,
                graph_args, use_autocast, args.opt_level, args.warmup, args.out,
            )
        elif args.mode == "microbench":
            metrics = _run_microbench(
                model, bundle.x.shape[0], graph_args, model_dtype, data_dtype, use_autocast, args.opt_level, args.warmup, args.steps,
            )
            _append_jsonl(args.out, {**base_record, "mode": "microbench", "status": "OK", **metrics})
    except torch.OutOfMemoryError as exc:
        peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if args.mode in ("bench", "microbench"):
            _append_jsonl(
                args.out,
                {
                    **base_record,
                    "status": "OOM",
                    "peak_vram_gb": peak_gb,
                    "error": str(exc).splitlines()[0][:200],
                },
            )
        else:
            print(f"[OOM] {tag} in mode={args.mode} (peak_vram_gb={peak_gb})", flush=True)


if __name__ == "__main__":
    main()
