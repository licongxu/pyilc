# Verification summary (ILC weight + pipeline GPU rewrite)

## Backends
`{'numpy': True, 'numba': True, 'jax': True, 'jax_gpu': True, 'cupy': True, 'auto': 'jax'}`

GPU 1 (`CUDA_VISIBLE_DEVICES=1`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`). Two consistent bench passes.

## Speedup vs numba (best of run 2; run 1 agrees)

| config | numba_s | jax_s | cupy_s | jax_x | max\|dw\| jax |
|--------|--------:|------:|-------:|------:|------------:|
| nside64_F6_C1 | 0.0752 | 0.0023 | 0.0028 | 33.4 | 2.22e-16 |
| nside128_F6_C2 | 0.5429 | 0.0072 | 0.0088 | 75.7 | 7.22e-16 |
| nside256_F9_C1 | 1.4012 | 0.0538 | 0.0529 | 26.1 | 1.94e-16 |
| nside512_F9_C2 | 8.3944 | 0.4736 | 0.5999 | 17.7 | 4.09e-16 |

Run 1 nside512 JAX `best_s=0.4865s` (also `< 1.11s` eager-JAX baseline). JAX `<` Numba on every config in both passes.

## Pipeline (cov-stack → weights → response → apply), nside512 F=9 C=2

| pass | cpu_best_s (copy/einsum/loop) | gpu_best_s (jax packed pipeline) | max\|dw\| |
|------|------------------------------:|---------------------------------:|----------:|
| 1 | 3.961 | 0.786 | 3.61e-16 |
| 2 | 4.013 | 0.768 | 3.61e-16 |

## pytest
`tests/test_ilc_linalg.py tests/test_wavelets_cpu_gpu_parity.py` — 22 passed.

## Fresh-process JAX import
`backend=jax`, `w.shape=(32, 4)`, `w A ≈ [1, 0]`.
