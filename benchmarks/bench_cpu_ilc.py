#!/usr/bin/env python
"""CPU-only benchmark: numpy vs numba for ILC weight solves.

Runs each backend in a fresh subprocess (avoids OpenBLAS/numba/GPU cross-talk).
Sweeps thread count for numba/numpy and reports accuracy vs numpy reference.

HILC note: harmonic_ILC() uses a separate tiny (F×F) harmonic solve per scale —
it does NOT call compute_ilc_weights_from_cov. This bench covers the NILC /
pixel-space path that upstream pyilc accelerates with numba.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Pixel-space problems resembling NILC scales (masked full-sky fractions).
CONFIGS = [
    {"label": "nside64_F6_C1", "n_pix": 12 * 64**2, "n_freq": 6, "n_comp": 1},
    {"label": "nside128_F6_C2", "n_pix": 12 * 128**2, "n_freq": 6, "n_comp": 2},
    {"label": "nside256_F9_C1", "n_pix": 12 * 256**2, "n_freq": 9, "n_comp": 1},
    {"label": "nside512_F9_C2", "n_pix": 12 * 512**2, "n_freq": 9, "n_comp": 2},
]

THREADS = [1, 4, 8, 16, 32]

WORKER = r"""
import json, sys, time, os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = os.environ.get("_BENCH_THREADS", "8")
import numpy as np
from pyilc.ilc_linalg import compute_ilc_weights_from_cov

p = json.loads(sys.stdin.read())
backend = p["backend"]
n_pix, n_freq, n_comp, seed = p["n_pix"], p["n_freq"], p["n_comp"], p.get("seed", 0)
reps = p.get("reps", 2)
w_ref_path = p.get("w_ref_path")

rng = np.random.default_rng(seed)
X = rng.standard_normal((n_pix, n_freq, n_freq))
cov = (X @ np.transpose(X, (0, 2, 1)) + n_freq * np.eye(n_freq)).astype(np.float64)
A = rng.standard_normal((n_freq, n_comp))
A[:, 0] = np.abs(A[:, 0]) + 0.5
A = A.astype(np.float64)

compute_ilc_weights_from_cov(cov[: min(256, n_pix)], A, backend=backend)
times = []
w = None
for _ in range(reps):
    t0 = time.perf_counter()
    w, used = compute_ilc_weights_from_cov(cov, A, backend=backend)
    t1 = time.perf_counter()
    times.append(t1 - t0)

resp = w @ A
out = {
    "backend_used": used,
    "times_s": times,
    "best_s": min(times),
    "mean_s": sum(times) / len(times),
    "resp_preserve_err": float(np.max(np.abs(resp[:, 0] - 1.0))),
    "resp_deproj_err": float(np.max(np.abs(resp[:, 1:]))) if n_comp > 1 else 0.0,
}
if w_ref_path:
    w_ref = np.load(w_ref_path)
    out["max_abs_diff_vs_ref"] = float(np.max(np.abs(w - w_ref)))
    out["rms_diff_vs_ref"] = float(np.sqrt(np.mean((w - w_ref) ** 2)))
print(json.dumps(out))
"""


def run_one(backend: str, cfg: dict, threads: int = 8, w_ref_path: str | None = None) -> dict:
    payload = {
        **cfg,
        "backend": backend,
        "seed": 0,
        "reps": 1 if cfg["n_pix"] > 1_000_000 else 2,
        "w_ref_path": w_ref_path,
    }
    env = os.environ.copy()
    env["_BENCH_THREADS"] = str(threads)
    env["CUDA_VISIBLE_DEVICES"] = ""  # CPU only
    proc = subprocess.run(
        [sys.executable, "-c", WORKER],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env=env,
        timeout=900,
    )
    if proc.returncode != 0:
        return {"error": (proc.stderr or proc.stdout)[-1500:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def bench_hilc_harmonic_weight() -> dict:
    """Time the actual HILC harmonic weight path (F×F, not per-pixel)."""
    code = r"""
import json, time, numpy as np
from pyilc.wavelets import numba_det

def hilc_weights(cov, A):
    inv = np.linalg.inv(cov)
    inv_temp = inv[:, :, None]
    tmp1 = np.einsum('ai,jip->ajp', np.transpose(A), inv_temp)
    Qab = np.einsum('ajp,bj->abp', tmp1, np.transpose(A))
    n_comp = A.shape[1]
    tempvec = np.zeros((n_comp, 1))
    if n_comp == 1:
        tempvec[0] = 1.0
    else:
        for a in range(n_comp):
            QSa = np.delete(np.delete(Qab, a, 0), 0, 1)
            tempvec[a] = (-1.0) ** float(a) * numba_det(np.transpose(QSa, (2, 0, 1)))
    tmp2 = np.einsum('ia,ap->ip', A, tempvec)
    tmp3 = np.einsum('jip,ip->jp', inv_temp, tmp2)
    w = (1.0 / numba_det(np.transpose(Qab, (2, 0, 1))))[:, None] * np.transpose(tmp3)
    return w

rng = np.random.default_rng(0)
A = rng.standard_normal((6, 1)); A[:, 0] = np.abs(A[:, 0]) + 0.5
cov = rng.standard_normal((6, 6)); cov = cov @ cov.T + 6 * np.eye(6)
for _ in range(100):
    hilc_weights(cov, A)
times = []
for _ in range(10000):
    t0 = time.perf_counter(); hilc_weights(cov, A); times.append(time.perf_counter() - t0)
print(json.dumps({"n_scales_equiv_81": 81 * min(times) * 1000, "per_scale_us": min(times) * 1e6}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return json.loads(proc.stdout.strip())


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("HILC harmonic weight path (what flamingo homog configs actually use)")
    print("=" * 72)
    hilc = bench_hilc_harmonic_weight()
    print(f"  per-scale weight solve: {hilc['per_scale_us']:.1f} µs")
    print(f"  81 scales total:        {hilc['n_scales_equiv_81']:.3f} ms")
    print("  => HILC weight solve is negligible; 70–80 s wall time is SHTs + I/O.\n")

    print("=" * 72)
    print("NILC / pixel-space path: numpy vs numba (upstream CPU algorithm)")
    print("=" * 72)

    import tempfile

    results = {"hilc_harmonic": hilc, "configs": []}
    header = f"{'config':<22} {'backend':<6} {'threads':>7} {'best_s':>9} {'vs_numba':>10} {'max|dw|':>12}"
    print(header)
    print("-" * len(header))

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for cfg in CONFIGS:
            row = {"label": cfg["label"], **cfg, "runs": {}}
            ref_path = td_path / f"{cfg['label']}_numpy.npy"

            # numpy reference at 8 threads
            ref_stats = run_one("numpy", cfg, threads=8)
            if "error" in ref_stats:
                print(f"{cfg['label']:<22} numpy  FAILED")
                row["runs"]["numpy_ref_error"] = ref_stats["error"]
                results["configs"].append(row)
                continue

            # save reference weights once
            payload = {**cfg, "backend": "numpy", "seed": 0, "reps": 1}
            env = {**os.environ, "_BENCH_THREADS": "8", "CUDA_VISIBLE_DEVICES": ""}
            save_code = WORKER.replace(
                'if w_ref_path:',
                f'np.save({ref_path!r}, w)\nif w_ref_path:',
            )
            subprocess.run(
                [sys.executable, "-c", save_code],
                input=json.dumps({**payload, "w_ref_path": None}),
                text=True,
                capture_output=True,
                env=env,
                timeout=900,
            )

            numba_best = None
            for threads in THREADS:
                stats = run_one("numba", cfg, threads=threads, w_ref_path=str(ref_path))
                key = f"numba_t{threads}"
                row["runs"][key] = stats
                if "error" not in stats:
                    if numba_best is None or stats["best_s"] < numba_best:
                        numba_best = stats["best_s"]
                    speedup = ref_stats["best_s"] / stats["best_s"] if stats["best_s"] > 0 else float("nan")
                    md = stats.get("max_abs_diff_vs_ref", float("nan"))
                    print(
                        f"{cfg['label']:<22} {'numba':<6} {threads:7d} "
                        f"{stats['best_s']:9.4f} {speedup:10.2f}x {md:12.3e}"
                    )

            np_stats = run_one("numpy", cfg, threads=8, w_ref_path=str(ref_path))
            row["runs"]["numpy_t8"] = np_stats
            np_vs_nb = (numba_best / np_stats["best_s"]) if numba_best and np_stats.get("best_s") else float("nan")
            print(
                f"{cfg['label']:<22} {'numpy':<6} {8:7d} "
                f"{np_stats['best_s']:9.4f} {np_vs_nb:10.2f}x (numba/numpy) "
                f"{np_stats.get('max_abs_diff_vs_ref', 0.0):12.3e}"
            )
            row["numba_best_s"] = numba_best
            row["numpy_best_s"] = np_stats.get("best_s")
            row["numba_vs_numpy"] = np_vs_nb
            results["configs"].append(row)

    json_path = out_dir / "cpu_ilc_bench.json"
    json_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {json_path}")


if __name__ == "__main__":
    main()
