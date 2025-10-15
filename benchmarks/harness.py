#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import random
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure local editable import works with src/ layout before any neurosym imports (helps linters, too)
repo_src = Path(__file__).resolve().parents[1] / "src"
if str(repo_src) not in sys.path:
    sys.path.insert(0, str(repo_src))

try:
    import torch
except Exception as e:  # pragma: no cover
    print(
        "ERROR: PyTorch is required to run benchmarks. Install with `pip install torch` "
        "or CPU wheels via `pip install --index-url https://download.pytorch.org/whl/cpu torch`."
    )
    raise

# YAML is optional dependency. Provide friendly message if missing.
try:
    import yaml  # type: ignore
except Exception as e:  # pragma: no cover
    print("ERROR: PyYAML is required to load benchmark configs. Install with `pip install pyyaml`.")
    raise

import importlib


def _get_make_engine():
    mod = importlib.import_module("neurosym.engine")
    return getattr(mod, "make_engine")


def _get_program_symbols():
    mod = importlib.import_module("neurosym.logic.program")
    Program = getattr(mod, "Program")
    ComposeRule = getattr(mod, "ComposeRule")
    return Program, ComposeRule


def _get_compose_binary_select():
    mod = importlib.import_module("neurosym.kernels")
    return getattr(mod, "compose_binary_select")


def _parse_dtype(dtype_str: str) -> "torch.dtype":
    s = str(dtype_str).lower()
    if s in ("float32", "fp32"):
        return torch.float32
    if s in ("float64", "fp64", "double"):
        return torch.float64
    if s in ("float16", "fp16", "half"):
        return torch.float16
    if s in ("bfloat16", "bf16"):
        return torch.bfloat16
    # Default
    return torch.float32


def _device_of(device_str: str) -> "torch.device":
    s = str(device_str).lower()
    if s == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _set_seed(seed: Optional[int], verbose: bool = False) -> int:
    env_seed = os.environ.get("NS_BENCH_SEED")
    if env_seed is not None:
        try:
            seed = int(env_seed)
        except Exception:
            pass
    if seed is None:
        seed = 123
    random.seed(seed)
    try:
        import numpy as np  # type: ignore
        np.random.seed(seed % (2**32 - 1))
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if verbose:
        print(f"[bench] RNG seeded with {seed}")
    return seed


def _bernoulli_uniform(
    shape: Tuple[int, ...], p: float, device: "torch.device", dtype: "torch.dtype"
) -> "torch.Tensor":
    if p <= 0.0:
        return torch.zeros(*shape, device=device, dtype=dtype)
    if p >= 1.0:
        return torch.rand(*shape, device=device, dtype=dtype)
    mask = torch.rand(*shape, device=device) < p
    vals = torch.rand(*shape, device=device, dtype=dtype)
    return vals * mask.to(dtype)


def _to_sparse_coo(dense: "torch.Tensor") -> "torch.Tensor":
    # Ensure 2D
    if dense.dim() != 2:
        raise ValueError(f"Expected 2D tensor, got {tuple(dense.shape)}")
    idx = (dense != 0).nonzero(as_tuple=False).T
    if idx.numel() == 0:
        return torch.sparse_coo_tensor(
            indices=torch.empty(2, 0, dtype=torch.long, device=dense.device),
            values=torch.empty(0, dtype=dense.dtype, device=dense.device),
            size=dense.shape,
            device=dense.device,
            dtype=dense.dtype,
        ).coalesce()
    vals = dense[idx[0], idx[1]]
    return torch.sparse_coo_tensor(
        idx, vals, size=dense.shape, device=dense.device, dtype=dense.dtype
    ).coalesce()


def _iso_now() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _summary(times: List[float]) -> Dict[str, float]:
    if not times:
        return {"mean_time_s": float("nan"), "std_time_s": float("nan")}
    if len(times) == 1:
        return {"mean_time_s": float(times[0]), "std_time_s": 0.0}
    return {
        "mean_time_s": float(statistics.mean(times)),
        "std_time_s": float(statistics.stdev(times)),
    }


def _build_program_from_sizes(
    X: int,
    Z: int,
    Y: int,
    device: "torch.device",
    dtype: "torch.dtype",
    p_r: Optional[float],
    p_s: Optional[float],
) -> Tuple["Program", "torch.Tensor", "torch.Tensor"]:
    Program, ComposeRule = _get_program_symbols()

    # Facts: R[X,Z], S[Z,Y]
    pr = 1.0 if p_r is None else float(p_r)
    ps = 1.0 if p_s is None else float(p_s)
    R = _bernoulli_uniform((X, Z), pr, device, dtype)
    S = _bernoulli_uniform((Z, Y), ps, device, dtype)

    predicate_shapes: Dict[str, Tuple[int, int]] = {
        "R": (X, Z),
        "S": (Z, Y),
        "T": (X, Y),
    }
    rules = [ComposeRule(head="T", left="R", right="S")]
    facts = {"R": R, "S": S}
    program = Program(predicate_shapes=predicate_shapes, facts=facts, rules=rules)
    return program, R, S


def run_engine_bench(
    cfg: Dict[str, Any],
    trials_override: Optional[int],
    out_device: "torch.device",
    out_dtype: "torch.dtype",
) -> Dict[str, Any]:
    sizes = cfg.get("sizes", {}) or {}
    X = int(sizes.get("X", 128))
    Z = int(sizes.get("Z", 128))
    Y = int(sizes.get("Y", 128))

    sparsity = cfg.get("sparsity", {}) or {}
    p_r = sparsity.get("p_r")
    p_s = sparsity.get("p_s")

    program, _R, _S = _build_program_from_sizes(X, Z, Y, out_device, out_dtype, p_r, p_s)

    # Build engine via factory and override kernel cfg if provided
    engine_cfg: Dict[str, Any] = {
        "engine": str(cfg.get("engine", "unrolled")),
        "implicit": cfg.get("implicit", {}) or {},
        "kernels": cfg.get("kernels", {}) or {},
        "max_steps": int(cfg.get("max_steps", 32)),
        "tol": float(cfg.get("tol", 1e-6)),
    }
    make_engine = _get_make_engine()
    engine = make_engine(engine_cfg)
    # Override kernel selection for both engines if specified
    kcfg = engine_cfg.get("kernels", {})
    if isinstance(kcfg, dict):
        if hasattr(engine, "kernel_selection") and "selection" in kcfg:
            setattr(engine, "kernel_selection", str(kcfg.get("selection")))
        if hasattr(engine, "sparse_threshold") and "sparse_threshold" in kcfg:
            setattr(engine, "sparse_threshold", float(kcfg.get("sparse_threshold", 0.05)))

    trials = int(trials_override or cfg.get("trials", 5))
    per_trial: List[Dict[str, Any]] = []
    times: List[float] = []

    for _t in range(trials):
        if out_device.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        start = time.perf_counter()
        store = engine.forward(program, device=out_device, dtype=out_dtype)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

        stats = getattr(engine, "last_stats", {}) or {}
        rec = {"time_s": float(elapsed)}
        for k in (
            "iterations",
            "converged",
            "residual",
            "tol",
            "solver",
            "anderson_m",
            "anderson_damping",
            "lin_solve",
            "max_lin_iters",
            "lin_tol",
            "lin_damping",
            "kernel_selection",
            "sparse_threshold",
        ):
            if k in stats:
                rec[k] = stats[k]
        per_trial.append(rec)

        # Light sanity check: ensure T exists and in [0,1]
        T = store.get("T")
        if T is None:
            raise RuntimeError("Engine returned store without 'T'")
        if not torch.is_floating_point(T):
            raise RuntimeError("Predicate 'T' is not floating point")
        if not torch.isfinite(T).all():
            raise RuntimeError("Non-finite values encountered in 'T'")

    return {
        "trials": per_trial,
        "summary": _summary(times),
    }


def run_kernel_microbench(
    cfg: Dict[str, Any], trials_override: Optional[int], device: "torch.device", dtype: "torch.dtype"
) -> Dict[str, Any]:
    compose_binary_select = _get_compose_binary_select()

    sizes = cfg.get("sizes", {}) or {}
    X = int(sizes.get("X", 128))
    Z = int(sizes.get("Z", 128))
    Y = int(sizes.get("Y", 128))

    sparsity = cfg.get("sparsity", {}) or {}
    p_r = float(sparsity.get("p_r", 1.0))
    p_s = float(sparsity.get("p_s", 1.0))

    # Prepare base dense tensors; convert to sparse for sparse path
    left_d = _bernoulli_uniform((X, Z), p_r, device, dtype)
    right_d = _bernoulli_uniform((Z, Y), p_s, device, dtype)

    left_s = _to_sparse_coo(left_d)
    right_s = _to_sparse_coo(right_d)

    trials = int(trials_override or cfg.get("trials", 5))
    kcfg = cfg.get("kernels", {}) or {}
    sparse_threshold = float(kcfg.get("sparse_threshold", 0.05))

    dense_times: List[float] = []
    sparse_times: List[float] = []

    # Dense kernel trials
    for _ in range(trials):
        start = time.perf_counter()
        out = compose_binary_select(
            left_d, right_d, selection="dense", sparse_threshold=sparse_threshold
        )
        elapsed = time.perf_counter() - start
        if not torch.isfinite(out).all():
            raise RuntimeError("compose_binary_select(dense) produced non-finite values")
        dense_times.append(elapsed)

    # Sparse kernel trials
    for _ in range(trials):
        start = time.perf_counter()
        out = compose_binary_select(
            left_s, right_s, selection="sparse", sparse_threshold=sparse_threshold
        )
        elapsed = time.perf_counter() - start
        if not torch.isfinite(out).all():
            raise RuntimeError("compose_binary_select(sparse) produced non-finite values")
        sparse_times.append(elapsed)

    return {
        "dense": {
            "trials": [{"time_s": float(t)} for t in dense_times],
            "summary": _summary(dense_times),
        },
        "sparse": {
            "trials": [{"time_s": float(t)} for t in sparse_times],
            "summary": _summary(sparse_times),
        },
    }


def _default_out_path(name_hint: str) -> Path:
    out_dir = Path("benchmarks") / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    return out_dir / f"{name_hint}-{ts}.json"


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Top-level YAML must be a mapping/dict.")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroSym benchmark harness")
    parser.add_argument("--config", type=str, help="Path to YAML config", default=None)
    parser.add_argument("--trials", type=int, help="Override trial count", default=None)
    parser.add_argument("--out", type=str, help="Output JSON path", default=None)
    parser.add_argument("--task", type=str, help="Override task: kernel|engine|both", default=None)
    parser.add_argument(
        "--selftest", action="store_true", help="Run a small 2x2 kernel bench and write JSON"
    )
    args = parser.parse_args()

    if args.selftest:
        cfg: Dict[str, Any] = {
            "task": "kernel",
            "sizes": {"X": 2, "Z": 2, "Y": 2},
            "kernels": {"sparse_threshold": 0.05},
            "trials": 1,
            "dtype": "float32",
            "device": "cpu",
        }
        seed = _set_seed(7, verbose=True)
        device = _device_of(cfg.get("device", "cpu"))
        dtype = _parse_dtype(cfg.get("dtype", "float32"))
        kernel_res = run_kernel_microbench(
            cfg, trials_override=args.trials, device=device, dtype=dtype
        )
        out_obj = {
            "schema_version": 1,
            "created_at": _iso_now(),
            "config": {
                "seed": seed,
                **cfg,
            },
            "kernel": kernel_res,
        }
        out_path = Path(args.out) if args.out else _default_out_path("selftest")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, indent=2)
        print(f"[bench] Selftest JSON written to {out_path}")
        return

    if not args.config:
        print("ERROR: --config is required unless --selftest is used.")
        sys.exit(2)

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"ERROR: config file not found: {cfg_path}")
        sys.exit(2)

    cfg = _load_yaml(cfg_path)
    seed = _set_seed(int(cfg.get("seed", 123)), verbose=True)

    task_cfg = str(args.task or cfg.get("task", "both")).lower()
    sizes = cfg.get("sizes", {}) or {}
    X = int(sizes.get("X", 128))
    Z = int(sizes.get("Z", 128))
    Y = int(sizes.get("Y", 128))

    device = _device_of(cfg.get("device", "cpu"))
    dtype = _parse_dtype(cfg.get("dtype", "float32"))

    out_name_hint = cfg_path.stem
    out_path = Path(args.out) if args.out else _default_out_path(out_name_hint)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    out_obj: Dict[str, Any] = {
        "schema_version": 1,
        "created_at": _iso_now(),
        "config": {
            # Snapshot minimal config metadata
            "task": task_cfg,
            "sizes": {"X": X, "Z": Z, "Y": Y},
            "sparsity": cfg.get("sparsity", {}),
            "engine": str(cfg.get("engine", "unrolled")),
            "implicit": cfg.get("implicit", {}),
            "kernels": cfg.get("kernels", {}),
            "trials": int(args.trials or cfg.get("trials", 5)),
            "dtype": str(cfg.get("dtype", "float32")),
            "device": str(cfg.get("device", "cpu")),
            "seed": seed,
        },
    }

    if task_cfg in ("engine", "both"):
        print("[bench] Running engine benchmark...")
        out_obj["engine"] = run_engine_bench(
            cfg, trials_override=args.trials, out_device=device, out_dtype=dtype
        )

    if task_cfg in ("kernel", "both"):
        print("[bench] Running kernel microbench (dense vs sparse kernels)...")
        out_obj["kernel"] = run_kernel_microbench(
            cfg, trials_override=args.trials, device=device, dtype=dtype
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)

    print(f"[bench] Results written to {out_path}")


if __name__ == "__main__":
    main()