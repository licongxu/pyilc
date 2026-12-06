#!/usr/bin/env python
"""
Time cov-stack → weights → response → map combination.

Compares the legacy CPU copy / einsum / channel-loop path against the
shipped GPU fused pipeline (assemble_cov_from_pair_maps + ilc_pixel_pipeline).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import numpy as np

# Match wavelets.py nside=512, F=9, C=2 scale
N_PIX = int(os.environ.get("PYILC_PIPE_NPIX", 12 * 512**2))
N_FREQ = int(os.environ.get("PYILC_PIPE_NFREQ", 9))
N_COMP = int(os.environ.get("PYILC_PIPE_NCOMP", 2))
REPS = int(os.environ.get("PYILC_PIPE_REPS", 2))


def _spd_and_pairs(n_pix, n_freq, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_pix, n_freq, n_freq))
    cov_pff = X @ np.transpose(X, (0, 2, 1)) + n_freq * np.eye(n_freq)
    cov_pff = cov_pff.astype(np.float64)
    pair_maps = []
    for a in range(n_freq):
        for b in range(a, n_freq):
            pair_maps.append(cov_pff[:, a, b].copy())
    A = rng.standard_normal((n_freq, N_COMP))
    A[:, 0] = np.abs(A[:, 0]) + 0.5
    A = A.astype(np.float64)
    maps_fp = rng.standard_normal((n_freq, n_pix)).astype(np.float64)
    return pair_maps, A, maps_fp


def _cpu_copy_einsum_loop(pair_maps, A, maps_fp, n_freq):
    """Legacy stages: (F,F,P) fill + transpose + numpy weights + einsum + channel loop."""
    from pyilc.ilc_linalg import compute_ilc_weights_from_cov

    n_pix = pair_maps[0].shape[0]
    sliced = np.zeros((n_freq, n_freq, n_pix), dtype=np.float64)
    k = 0
    for a in range(n_freq):
        for b in range(a, n_freq):
            sliced[a, b] = pair_maps[k]
            if a != b:
                sliced[b, a] = sliced[a, b]
            k += 1
    cov = np.transpose(sliced, (2, 1, 0))
    del sliced
    w, used = compute_ilc_weights_from_cov(cov, A, backend="numpy")
    del cov
    response = np.einsum("pi,ia->ap", w, A)
    combined = np.zeros(n_pix, dtype=np.float64)
    for a in range(n_freq):
        combined += w[:, a] * maps_fp[a]
    return w, response, combined, used


def _gpu_shipped(pair_maps, A, maps_fp, n_freq):
    from pyilc.ilc_linalg import ilc_pixel_pipeline_from_pairs

    return ilc_pixel_pipeline_from_pairs(pair_maps, n_freq, A, maps_fp, backend="jax")


def main():
    out_path = Path(os.environ.get("PYILC_PIPE_OUT", "benchmarks/results/ilc_pipeline_bench.json"))
    print(f"pipeline n_pix={N_PIX} n_freq={N_FREQ} n_comp={N_COMP}", flush=True)
    pair_maps, A, maps_fp = _spd_and_pairs(N_PIX, N_FREQ)

    # warmup GPU
    from pyilc.ilc_linalg import ilc_pixel_pipeline_from_pairs

    ilc_pixel_pipeline_from_pairs(
        [p[:512] for p in pair_maps], N_FREQ, A, maps_fp[:, :512], backend="jax"
    )

    cpu_times = []
    gpu_times = []
    last = {}
    for i in range(REPS):
        t0 = time.perf_counter()
        w_cpu, r_cpu, c_cpu, used_cpu = _cpu_copy_einsum_loop(pair_maps, A, maps_fp, N_FREQ)
        cpu_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        w_gpu, r_gpu, c_gpu, used_gpu = _gpu_shipped(pair_maps, A, maps_fp, N_FREQ)
        gpu_times.append(time.perf_counter() - t0)

        last = {
            "cpu_used": used_cpu,
            "gpu_used": used_gpu,
            "max_abs_dw": float(np.max(np.abs(w_gpu - w_cpu))),
            "max_abs_dmap": float(np.max(np.abs(c_gpu - c_cpu))),
            "resp_max_abs_preserved_minus_1": float(np.max(np.abs(r_gpu[:, 0] - 1.0))),
            "resp_max_abs_deproj": float(np.max(np.abs(r_gpu[:, 1:]))),
        }
        print(
            f"rep {i}: cpu={cpu_times[-1]:.4f}s gpu={gpu_times[-1]:.4f}s "
            f"backend={used_gpu} max|dw|={last['max_abs_dw']:.3e}",
            flush=True,
        )

    result = {
        "n_pix": N_PIX,
        "n_freq": N_FREQ,
        "n_comp": N_COMP,
        "cpu_times_s": cpu_times,
        "gpu_times_s": gpu_times,
        "cpu_best_s": min(cpu_times),
        "gpu_best_s": min(gpu_times),
        **last,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if result["gpu_used"] != "jax":
        print("FAIL: GPU path did not use jax", file=sys.stderr)
        sys.exit(1)
    if result["gpu_best_s"] >= result["cpu_best_s"]:
        print("FAIL: GPU pipeline not faster than CPU copy/loop", file=sys.stderr)
        sys.exit(1)
    if result["max_abs_dw"] > 1e-9:
        print("FAIL: weight mismatch", file=sys.stderr)
        sys.exit(1)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
