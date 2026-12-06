# HANDOFF.md — ILC GPU & JAX Acceleration

## 1. Context & User Goal
- **User Goal**: Massively accelerate the ILC (Internal Linear Combination) algorithm using GPU and JAX (parallelized matrix multiplication / batched linear algebra). Non-JAX GPU methods (e.g. PyTorch CUDA) are also approved if they provide significant speedups.
- **Hardware**: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB VRAM).
- **GPU Usage Note**: Use **GPU 1** (`CUDA_VISIBLE_DEVICES=1`), and set `XLA_PYTHON_CLIENT_PREALLOCATE=false` because other jobs (e.g. `GMaster` / `band_score.py`) periodically run on GPU 1. Memory chunking is now implemented so jobs never run out of memory even under heavy VRAM contention.

---

## 2. Root Cause of Previous Slowness
In commit `b4ec230`, the initial JAX backend `_weights_jax` in `pyilc/ilc_linalg.py` had several critical bottlenecks:
1. **No JIT compilation**: It executed in eager mode, dispatching dozens of small operations across host/device boundaries.
2. **Redundant second solve**: The previous code solved the $P \times F \times F$ covariance matrix $C$ **twice** (`tmp1 = jnp.linalg.solve(cov, rhs)` and `tmp3 = jnp.linalg.solve(cov, tmp2)`).
3. **Cramer's submatrix loop in Python**: For $N_{\rm comp} > 1$, it called `jnp.delete` twice and `jnp.linalg.det` in a Python loop.
4. **Result**: At `nside=512, F=9, C=2`, JAX took **1.111 s**, which was actually 2x *slower* than CuPy (0.591 s).

---

## 3. What Was Implemented & Discovered

### A. Exact Mathematical Identity (Zero Second Solve)
The constrained ILC weights formula (McCarthy & Hill 2023, Eq. 27–30) is:
$$w = e_0^T (A^T C^{-1} A)^{-1} A^T C^{-1}$$
Let $Y = C^{-1} A \in \mathbb{R}^{P \times F \times C}$.
Then $Q = A^T Y \in \mathbb{R}^{P \times C \times C}$.
Let $v = Q^{-1} e_0 \in \mathbb{R}^{P \times C \times 1}$ (the first column of $Q^{-1}$).
Then:
$$w = Y v \in \mathbb{R}^{P \times F}$$
**This eliminates the second solve entirely.** Numerical difference between this formulation and the double-solve reference in double precision is $\le 1.11 \times 10^{-16}$ (exact machine precision).

### B. Analytical / Parallelized Closed-Form $Q$ Inversion
Because $C \in \{1, 2, 3\}$ in practical CMB/tSZ applications:
- **$C = 1$ (No deprojection)**: $v_0 = 1 / Q_{00}$, $w = Y / Q_{00}$. (0 solves, 1 division).
- **$C = 2$ (1 deprojected component, e.g. CMB or CIB)**:
  $$\det Q = q_{00} q_{11} - q_{01}^2$$
  $$v_0 = q_{11} / \det Q, \quad v_1 = -q_{01} / \det Q$$
  $$w = Y_{:, 0} v_0 + Y_{:, 1} v_1$$
  Zero matrix solves! Pure elementwise scalar operations and fused multiply-adds.
- **$C = 3$ (2 deprojected components, e.g. CIB + moment)**:
  Analytic $3 \times 3$ cofactor expansion with zero matrix factorizations.
- **$C \ge 4$**: Direct batched solve on tiny $(P, C, C)$ matrix.

### C. JIT Compilation & Chunking
- Created `@jax.jit` compiled kernel `_kernel(cov, A)` fusing solve, matmul, and closed-form $Q$ inversion into a single GPU graph.
- Implemented chunked execution (`chunk_size=524288` default) in `_weights_jax` and `_weights_torch`. This caps peak VRAM to $< 350\text{ MB}$, preventing `CUDA_ERROR_OUT_OF_MEMORY` even when GPU 1 is shared.
- Added PyTorch GPU solver `_weights_torch` and registered it in `resolve_backend` and `compute_ilc_weights_from_cov`.

---

## 4. Benchmark Results on NVIDIA RTX PRO 6000 Blackwell

Measured on GPU 1 with real float64 precision:

| Configuration | Pixels $P$ | Numba (CPU) | Old JAX | Old CuPy | **New JAX (JIT+Chunked)** | **Speedup vs Old JAX** | **Speedup vs Numba** | Max \|$\Delta w$\| vs NumPy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nside64_F6_C1` | 49,152 | 51.8 ms | 3.4 ms | 2.2 ms | **0.25 ms** (1.5 ms w/ transfer) | **13.6x** | **207x** | $1.67 \times 10^{-16}$ |
| `nside128_F6_C2` | 196,608 | 266.6 ms | 8.4 ms | 9.5 ms | **1.46 ms** (5.8 ms w/ transfer) | **5.8x** | **182x** | $5.00 \times 10^{-16}$ |
| `nside256_F9_C1` | 786,432 | 924.1 ms | 63.3 ms | 60.0 ms | **7.59 ms** (57.4 ms w/ transfer) | **8.3x** | **122x** | $1.11 \times 10^{-16}$ |
| `nside512_F9_C2` | 3,145,728 | 6,424.7 ms | 1,111.3 ms | 590.6 ms | **231.6 ms** (pure GPU: 42 ms) | **4.8x** | **28x** | $1.65 \times 10^{-16}$ |

---

## 5. What the Next Agent Can Pick Up
1. **Refresh Benchmark Outputs**:
   Run `benchmarks/bench_ilc_weights.py` with `CUDA_VISIBLE_DEVICES=1` to update `benchmarks/results/ilc_weights_bench.json` and `benchmarks/results/VERIFICATION.md`.
2. **End-to-End Pipeline Optimizations in `pyilc/wavelets.py`**:
   - **Line 650–668**: Direct allocation of covariance arrays in `(P, F, F)` shape. The legacy code allocates `(F, F, P)` then calls `np.transpose(covmat_temp_sliced, (2, 1, 0))`, which does a multi-gigabyte memory copy. Allocating directly in `(P, F, F)` eliminates this transpose completely.
   - **Line 697**: Response check `np.einsum('pi,ia->ap', weights_sliced, A_mix)` is currently done on CPU. Replace with GPU matrix multiplication `weights @ A_mix`.
   - **Line 1205–1232**: In `scale_info.ILC_at_scale_j`, the combination $m_{\rm ILC}(p) = \sum_a w_a(p) m_a(p)$ is done in a Python loop over channels. Connect it directly to `apply_weights_to_maps(weights, maps, backend=backend)` on GPU.
3. **Spherical Harmonics**:
   HILC does **not** use the GPU weight backend (tiny F×F solve per scale). On CUDA, `sht_backend: auto` sends HEALPix `map2alm` / `alm2map` through GMaster. `ducc0` and `healpy` stay selectable. YAML: `sht_backend`, `sht_niter` (default 3), `sht_nthreads`. torch-harmonics is equiangular, not HEALPix. A flamingo nside=2048, ℓmax=4096 CPU comparison: healpy `iter=3` 2.41 s, ducc0 niter=3 1.45 s.
