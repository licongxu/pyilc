"""
Core constrained-ILC weight linear algebra for NILC/HILC.

Implements Eqs. (29)–(30) of McCarthy & Hill 2023 (arXiv:2307.01043) for a
stack of per-pixel frequency–frequency covariance matrices.

Backends
--------
- ``numpy``: pure NumPy (reference; fixed for NumPy 2.x batched solve API)
- ``numba``: original pixel-parallel CPU path (default legacy behavior)
- ``jax``:   GPU/CPU via JAX (preferred GPU path)
- ``cupy``:  GPU via CuPy (optional if CuPy + CUDA libs are available)
- ``auto``:  jax if a GPU is visible, else numba, else numpy

Public entry point: :func:`compute_ilc_weights_from_cov`.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Backend discovery
# ---------------------------------------------------------------------------

_BACKEND_CACHE: dict = {}


def _jax_available() -> bool:
    try:
        import jax  # noqa: F401
        return True
    except Exception:
        return False


def _jax_has_gpu() -> bool:
    try:
        import jax
        return any(d.platform == "gpu" for d in jax.devices())
    except Exception:
        return False


def _cupy_available() -> bool:
    try:
        import cupy as cp  # noqa: F401
        # Probe device count only — avoid allocating GPU memory here so that
        # discovery does not perturb subsequent CPU/numba runs in-process.
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _torch_has_gpu() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


def resolve_backend(backend: str = "auto") -> str:
    """Resolve a user backend request to a concrete backend name."""
    backend = (backend or "auto").lower().strip()
    if backend in _BACKEND_CACHE:
        return _BACKEND_CACHE[backend]

    if backend == "auto":
        if _jax_available() and _jax_has_gpu():
            chosen = "jax"
        else:
            try:
                from numba import njit  # noqa: F401
                chosen = "numba"
            except Exception:
                chosen = "numpy"
    elif backend == "jax":
        if not _jax_available():
            raise ImportError("backend='jax' requested but jax is not importable")
        chosen = "jax"
    elif backend == "torch":
        if not _torch_available():
            raise ImportError("backend='torch' requested but torch is not importable")
        chosen = "torch"
    elif backend == "cupy":
        if not _cupy_available():
            raise ImportError(
                "backend='cupy' requested but cupy/CUDA is not usable "
                "(check LD_LIBRARY_PATH for libcublas, etc.)"
            )
        chosen = "cupy"
    elif backend == "numba":
        from numba import njit  # noqa: F401
        chosen = "numba"
    elif backend == "numpy":
        chosen = "numpy"
    else:
        raise ValueError(
            f"Unknown backend {backend!r}; choose from "
            "'auto', 'numpy', 'numba', 'jax', 'cupy', 'torch'"
        )

    _BACKEND_CACHE[backend] = chosen
    return chosen


def available_backends() -> dict:
    """Return discovery info useful for tests and benchmarks."""
    info = {
        "numpy": True,
        "numba": False,
        "jax": False,
        "jax_gpu": False,
        "torch": False,
        "torch_gpu": False,
        "cupy": False,
        "auto": None,
    }
    try:
        from numba import njit  # noqa: F401
        info["numba"] = True
    except Exception:
        pass
    info["jax"] = _jax_available()
    info["jax_gpu"] = _jax_has_gpu() if info["jax"] else False
    info["torch"] = _torch_available()
    info["torch_gpu"] = _torch_has_gpu() if info["torch"] else False
    info["cupy"] = _cupy_available()
    info["auto"] = resolve_backend("auto")
    return info


# ---------------------------------------------------------------------------
# Covariance assembly: frequency-pair maps → solver layout (P, F, F)
# ---------------------------------------------------------------------------

def pair_index_matrix(n_freq: int) -> np.ndarray:
    """Integer gather index mapping packed upper-tri pairs to a symmetric (F, F)."""
    idx = np.empty((n_freq, n_freq), dtype=np.intp)
    k = 0
    for a in range(n_freq):
        for b in range(a, n_freq):
            idx[a, b] = k
            idx[b, a] = k
            k += 1
    return idx


def assemble_cov_from_pair_maps(pair_maps, n_freq: int) -> np.ndarray:
    """
    Build per-pixel covariances in the ``(P, F, F)`` solver layout.

    ``pair_maps`` is the upper-triangular stack used by
    ``wavelets.weights_from_covmat_at_scale_j``: length ``F*(F+1)/2``,
    order ``(00, 01, …, 0F-1, 11, …, FF)``, each entry shape ``(P,)``.

    Fills ``(P, F, F)`` directly (no ``(F, F, P)`` allocation and no host
    transpose-copy).
    """
    n_pairs = n_freq * (n_freq + 1) // 2
    if len(pair_maps) != n_pairs:
        raise ValueError(
            f"expected {n_pairs} pair maps for n_freq={n_freq}, got {len(pair_maps)}"
        )
    packed = _stack_pair_maps(pair_maps)
    return packed[:, pair_index_matrix(n_freq)]


def _stack_pair_maps(pair_maps) -> np.ndarray:
    return np.stack(
        [np.asarray(p, dtype=np.float64).reshape(-1) for p in pair_maps],
        axis=1,
    )


def _maps_as_pf(weights: np.ndarray, maps: np.ndarray) -> np.ndarray:
    """Accept maps as (F, P) or (P, F); return (P, F)."""
    return _maps_as_pf_shapes(weights.shape[0], weights.shape[1], maps)


def _maps_as_pf_shapes(n_pix: int, n_freq: int, maps: np.ndarray) -> np.ndarray:
    maps = np.asarray(maps, dtype=np.float64)
    if maps.shape == (n_freq, n_pix):
        return np.ascontiguousarray(maps.T)
    if maps.shape == (n_pix, n_freq):
        return maps
    raise ValueError(
        f"maps shape {maps.shape} incompatible with weights {(n_pix, n_freq)}"
    )


# ---------------------------------------------------------------------------
# NumPy reference implementation (matches wavelets.py non-numba branch,
# with NumPy 2.x-safe batched solves).
# ---------------------------------------------------------------------------

def _weights_numpy(cov: np.ndarray, A_mix: np.ndarray) -> np.ndarray:
    """
    Parameters
    ----------
    cov : (P, F, F) array
        Per-pixel covariance matrices (must be SPD / well-conditioned).
    A_mix : (F, C) array
        Mixing matrix: column 0 is the preserved component SED; remaining
        columns are deprojected component SEDs.

    Returns
    -------
    weights : (P, F) array
    """
    cov = np.asarray(cov, dtype=np.float64)
    A_mix = np.asarray(A_mix, dtype=np.float64)
    n_pix, n_freq, n_freq2 = cov.shape
    assert n_freq == n_freq2
    assert A_mix.shape[0] == n_freq
    n_comp = A_mix.shape[1]

    # solve C w = A  -> tmp1 (P, F, C); full transpose -> (C, F, P)
    rhs = np.broadcast_to(A_mix, (n_pix,) + A_mix.shape).copy()
    tmp1 = np.linalg.solve(cov, rhs)
    tmp1 = np.transpose(tmp1)  # (C, F, P)

    # Q_{αβ}(p) = A^T C^{-1} A  as einsum matching original code
    Qab_pix = np.einsum("ajp,bj->abp", tmp1, np.transpose(A_mix), optimize=True)

    tempvec = np.zeros((n_comp, n_pix), dtype=np.float64)
    if n_comp == 1:
        tempvec[0] = 1.0
    else:
        for a in range(n_comp):
            QSa = np.delete(np.delete(Qab_pix, a, 0), 0, 1)
            tempvec[a] = ((-1.0) ** float(a)) * np.linalg.det(
                np.transpose(QSa, (2, 0, 1))
            )

    tmp2 = np.einsum("ia,ap->ip", A_mix, tempvec, optimize=True)  # (F, P)
    # NumPy 2.x: 2-D rhs (P, F) is ambiguous vs (M, K); force (P, F, 1)
    tmp3 = np.linalg.solve(cov, np.transpose(tmp2)[..., None])[..., 0]  # (P, F)
    tmp3 = np.transpose(tmp3)  # (F, P)

    detQ = np.linalg.det(np.transpose(Qab_pix, (2, 0, 1)))  # (P,)
    weights = (1.0 / detQ)[:, None] * np.transpose(tmp3)  # (P, F)
    return weights


# ---------------------------------------------------------------------------
# Numba path (re-implements the original wavelets helpers in one place)
# ---------------------------------------------------------------------------

def _get_numba_kernels():
    from numba import njit, prange

    @njit(parallel=True)
    def jit_linsolve(A, b):
        m = A.shape[0]
        n = A.shape[-1]
        k = b.shape[-1]
        ret = np.empty((m, n, k))
        for i in prange(m):
            ret[i, :] = np.linalg.solve(A[i], b)
        return ret

    @njit(parallel=True)
    def jit_linsolve_parallelb(A, b):
        m = A.shape[0]
        k = b.shape[-1]
        ret = np.empty((m, k))
        for i in prange(m):
            ret[i, :] = np.linalg.solve(A[i], b[i])
        return ret

    @njit(parallel=True)
    def jit_det(A):
        m = A.shape[0]
        ret = np.empty((m))
        for i in prange(m):
            ret[i] = np.linalg.det(A[i])
        return ret

    @njit(parallel=True)
    def jit_matmul(A, b):
        m = A.shape[0]
        n = A.shape[1]
        ret = np.empty((m, n, n))
        for i in prange(m):
            ret[i] = np.dot(A[i], b)
        return ret

    return jit_linsolve, jit_linsolve_parallelb, jit_det, jit_matmul


_NUMBA_KERNELS = None


def _weights_numba(cov: np.ndarray, A_mix: np.ndarray) -> np.ndarray:
    global _NUMBA_KERNELS
    if _NUMBA_KERNELS is None:
        _NUMBA_KERNELS = _get_numba_kernels()
    jit_linsolve, jit_linsolve_parallelb, jit_det, jit_matmul = _NUMBA_KERNELS

    cov = np.asarray(cov, dtype=np.float64)
    A_mix = np.asarray(A_mix, dtype=np.float64)
    n_pix = cov.shape[0]
    n_comp = A_mix.shape[1]

    tmp1 = jit_linsolve(cov, A_mix)
    tmp1 = np.transpose(tmp1)
    Qab_pix = np.transpose(jit_matmul(np.transpose(tmp1, (2, 0, 1)), A_mix), (1, 2, 0))

    tempvec = np.zeros((n_comp, n_pix), dtype=np.float64)
    if n_comp == 1:
        tempvec[0] = 1.0
    else:
        for a in range(n_comp):
            QSa = np.delete(np.delete(Qab_pix, a, 0), 0, 1)
            tempvec[a] = ((-1.0) ** float(a)) * jit_det(np.transpose(QSa, (2, 0, 1)))

    tmp2 = np.einsum("ia,ap->ip", A_mix, tempvec)
    tmp3 = np.transpose(jit_linsolve_parallelb(cov, np.transpose(tmp2)))
    weights = (1.0 / jit_det(np.transpose(Qab_pix, (2, 0, 1))))[:, None] * np.transpose(
        tmp3
    )
    return weights


# ---------------------------------------------------------------------------
# JAX GPU/CPU path (JIT, batched matmul, closed-form Q, fused pipeline)
# ---------------------------------------------------------------------------

_JAX_KERNELS = None
_DEFAULT_CHUNK = 524288


def _get_jax_kernels():
    global _JAX_KERNELS
    if _JAX_KERNELS is not None:
        return _JAX_KERNELS

    import jax
    import jax.numpy as jnp

    try:
        jax.config.update("jax_enable_x64", True)
    except Exception:
        pass

    def _weights_body(cov, A):
        # cov: (P, F, F), A: (F, C)
        # C Y = A -> Y: (P, F, C); Q = A^T Y: (P, C, C)
        Y = jnp.linalg.solve(cov, A)
        Q = jnp.matmul(jnp.swapaxes(A, 0, 1), Y)
        C = A.shape[1]
        if C == 1:
            q = Q[:, 0, 0]
            w = Y[:, :, 0] / q[:, None]
        elif C == 2:
            q00 = Q[:, 0, 0]
            q01 = Q[:, 0, 1]
            q11 = Q[:, 1, 1]
            det = q00 * q11 - q01 * q01
            v0 = q11 / det
            v1 = -q01 / det
            w = Y[:, :, 0] * v0[:, None] + Y[:, :, 1] * v1[:, None]
        elif C == 3:
            q00, q01, q02 = Q[:, 0, 0], Q[:, 0, 1], Q[:, 0, 2]
            q11, q12, q22 = Q[:, 1, 1], Q[:, 1, 2], Q[:, 2, 2]
            c0 = q11 * q22 - q12 * q12
            c1 = q02 * q12 - q01 * q22
            c2 = q01 * q12 - q02 * q11
            det = q00 * c0 + q01 * c1 + q02 * c2
            v = jnp.stack([c0, c1, c2], axis=-1) / det[:, None]
            w = jnp.matmul(Y, v[..., None])[..., 0]
        else:
            e0 = jnp.zeros((C, 1), dtype=A.dtype).at[0, 0].set(1.0)
            v = jnp.linalg.solve(Q, e0)
            w = jnp.matmul(Y, v)[..., 0]
        return w

    @jax.jit
    def weights_kernel(cov, A):
        return _weights_body(cov, A)

    @jax.jit
    def response_kernel(w, A):
        return jnp.matmul(w, A)

    @jax.jit
    def apply_kernel(w, maps_pf):
        # batched (P,1,F) @ (P,F,1) -> (P,)
        return jnp.matmul(w[:, None, :], maps_pf[:, :, None])[:, 0, 0]

    @jax.jit
    def pipeline_kernel(cov, A, maps_pf):
        w = _weights_body(cov, A)
        resp = jnp.matmul(w, A)
        combined = jnp.matmul(w[:, None, :], maps_pf[:, :, None])[:, 0, 0]
        return w, resp, combined

    @jax.jit
    def packed_weights_kernel(packed, A, idx):
        cov = packed[:, idx]
        return _weights_body(cov, A)

    @jax.jit
    def packed_pipeline_kernel(packed, A, maps_pf, idx):
        cov = packed[:, idx]
        w = _weights_body(cov, A)
        resp = jnp.matmul(w, A)
        combined = jnp.matmul(w[:, None, :], maps_pf[:, :, None])[:, 0, 0]
        return w, resp, combined

    _JAX_KERNELS = {
        "weights": weights_kernel,
        "response": response_kernel,
        "apply": apply_kernel,
        "pipeline": pipeline_kernel,
        "packed_weights": packed_weights_kernel,
        "packed_pipeline": packed_pipeline_kernel,
    }
    return _JAX_KERNELS


def _jax_for_chunks(n_pix, chunk_size, dispatch, write):
    """Run one pixel-chunk at a time so peak VRAM stays at a single chunk."""
    for start in range(0, n_pix, chunk_size):
        end = min(start + chunk_size, n_pix)
        write(start, end, dispatch(start, end))


def _weights_jax(cov: np.ndarray, A_mix: np.ndarray, chunk_size: int = _DEFAULT_CHUNK) -> np.ndarray:
    import jax.numpy as jnp

    kernel = _get_jax_kernels()["weights"]
    cov = np.asarray(cov, dtype=np.float64)
    A_j = jnp.asarray(np.asarray(A_mix, dtype=np.float64))
    n_pix = cov.shape[0]
    n_freq = A_mix.shape[0]

    if n_pix <= chunk_size:
        w = kernel(jnp.asarray(cov), A_j)
        return np.asarray(w, dtype=np.float64)

    out = np.empty((n_pix, n_freq), dtype=np.float64)

    def dispatch(start, end):
        return kernel(jnp.asarray(cov[start:end]), A_j)

    def write(start, end, w_chunk):
        out[start:end] = np.asarray(w_chunk, dtype=np.float64)

    _jax_for_chunks(n_pix, chunk_size, dispatch, write)
    return out


# ---------------------------------------------------------------------------
# PyTorch GPU/CPU path
# ---------------------------------------------------------------------------

def _weights_torch(cov: np.ndarray, A_mix: np.ndarray, chunk_size: int = 524288) -> np.ndarray:
    import torch

    cov = np.asarray(cov, dtype=np.float64)
    A = np.asarray(A_mix, dtype=np.float64)
    n_pix = cov.shape[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    A_t = torch.as_tensor(A, device=device, dtype=torch.float64)
    C = A.shape[1]

    def _solve_chunk(cov_sub):
        cov_t = torch.as_tensor(cov_sub, device=device, dtype=torch.float64)
        Y = torch.linalg.solve(cov_t, A_t)
        Q = torch.matmul(A_t.transpose(0, 1), Y)
        if C == 1:
            q = Q[:, 0, 0]
            w = Y[:, :, 0] / q.unsqueeze(-1)
        elif C == 2:
            q00 = Q[:, 0, 0]
            q01 = Q[:, 0, 1]
            q11 = Q[:, 1, 1]
            det = q00 * q11 - q01 * q01
            v0 = q11 / det
            v1 = -q01 / det
            w = Y[:, :, 0] * v0.unsqueeze(-1) + Y[:, :, 1] * v1.unsqueeze(-1)
        else:
            e0 = torch.zeros((C, 1), dtype=torch.float64, device=device)
            e0[0, 0] = 1.0
            v = torch.linalg.solve(Q, e0)
            w = torch.matmul(Y, v).squeeze(-1)
        if device == "cuda":
            torch.cuda.synchronize()
        return w.cpu().numpy()

    if n_pix <= chunk_size:
        return _solve_chunk(cov)

    out = np.empty((n_pix, A.shape[0]), dtype=np.float64)
    for start in range(0, n_pix, chunk_size):
        end = min(start + chunk_size, n_pix)
        out[start:end] = _solve_chunk(cov[start:end])
    return out


# ---------------------------------------------------------------------------
# CuPy path
# ---------------------------------------------------------------------------

def _weights_cupy(cov: np.ndarray, A_mix: np.ndarray) -> np.ndarray:
    import cupy as cp

    cov_g = cp.asarray(np.asarray(cov, dtype=np.float64))
    A_g = cp.asarray(np.asarray(A_mix, dtype=np.float64))
    n_pix = cov_g.shape[0]
    n_comp = int(A_g.shape[1])

    rhs = cp.broadcast_to(A_g, (n_pix,) + A_g.shape).copy()
    tmp1 = cp.linalg.solve(cov_g, rhs)
    tmp1 = cp.transpose(tmp1)
    Qab_pix = cp.einsum("ajp,bj->abp", tmp1, cp.transpose(A_g))

    if n_comp == 1:
        tempvec = cp.ones((1, n_pix), dtype=cov_g.dtype)
    else:
        rows = []
        for a in range(n_comp):
            QSa = cp.delete(cp.delete(Qab_pix, a, axis=0), 0, axis=1)
            det = cp.linalg.det(cp.transpose(QSa, (2, 0, 1)))
            rows.append(((-1.0) ** float(a)) * det)
        tempvec = cp.stack(rows, axis=0)

    tmp2 = cp.einsum("ia,ap->ip", A_g, tempvec)
    tmp3 = cp.linalg.solve(cov_g, cp.transpose(tmp2)[..., None])[..., 0]
    tmp3 = cp.transpose(tmp3)
    detQ = cp.linalg.det(cp.transpose(Qab_pix, (2, 0, 1)))
    weights = (1.0 / detQ)[:, None] * cp.transpose(tmp3)
    return cp.asnumpy(weights)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_ilc_weights_from_cov(
    cov: np.ndarray,
    A_mix: np.ndarray,
    backend: str = "auto",
) -> Tuple[np.ndarray, str]:
    """
    Compute constrained ILC weights from per-pixel covariances.

    Parameters
    ----------
    cov : array, shape (N_pix, N_freq, N_freq)
    A_mix : array, shape (N_freq, N_comp)
    backend : {'auto', 'numpy', 'numba', 'jax', 'cupy', 'torch'}

    Returns
    -------
    weights : ndarray, shape (N_pix, N_freq)
    backend_used : str
    """
    chosen = resolve_backend(backend)
    if chosen == "numpy":
        w = _weights_numpy(cov, A_mix)
    elif chosen == "numba":
        w = _weights_numba(cov, A_mix)
    elif chosen == "jax":
        w = _weights_jax(cov, A_mix)
    elif chosen == "torch":
        w = _weights_torch(cov, A_mix)
    elif chosen == "cupy":
        w = _weights_cupy(cov, A_mix)
    else:
        raise RuntimeError(f"unhandled backend {chosen}")
    return np.asarray(w, dtype=np.float64), chosen


def compute_ilc_weights_from_pair_maps(
    pair_maps,
    n_freq: int,
    A_mix: np.ndarray,
    backend: str = "auto",
    chunk_size: int = _DEFAULT_CHUNK,
) -> Tuple[np.ndarray, str]:
    """
    Constrained ILC weights from frequency-pair maps (wavelets layout).

    On JAX, unpacks the packed upper triangle to ``(P, F, F)`` on device
    (no host ``(P, F, F)`` copy). Other backends unpack on host then solve.
    """
    n_pairs = n_freq * (n_freq + 1) // 2
    if len(pair_maps) != n_pairs:
        raise ValueError(
            f"expected {n_pairs} pair maps for n_freq={n_freq}, got {len(pair_maps)}"
        )
    packed = np.ascontiguousarray(_stack_pair_maps(pair_maps))
    A_mix = np.asarray(A_mix, dtype=np.float64)
    chosen = resolve_backend(backend)
    if chosen == "jax":
        import jax.numpy as jnp

        kernel = _get_jax_kernels()["packed_weights"]
        idx = jnp.asarray(pair_index_matrix(n_freq))
        A_j = jnp.asarray(A_mix)
        n_pix = packed.shape[0]
        n_f = A_mix.shape[0]
        if n_pix <= chunk_size:
            w = kernel(jnp.asarray(packed), A_j, idx)
            return np.asarray(w, dtype=np.float64), chosen
        out = np.empty((n_pix, n_f), dtype=np.float64)

        def dispatch(start, end):
            return kernel(jnp.asarray(packed[start:end]), A_j, idx)

        def write(start, end, w_chunk):
            out[start:end] = np.asarray(w_chunk, dtype=np.float64)

        _jax_for_chunks(n_pix, chunk_size, dispatch, write)
        return out, chosen
    cov = packed[:, pair_index_matrix(n_freq)]
    return compute_ilc_weights_from_cov(cov, A_mix, backend=chosen)


def ilc_response(
    weights: np.ndarray,
    A_mix: np.ndarray,
    backend: str = "auto",
) -> Tuple[np.ndarray, str]:
    """
    Constraint response ``w A`` with shape ``(N_pix, N_comp)``.

    Column 0 is the preserved-component response (should be 1); remaining
    columns are deprojected-component responses (should be 0).
    """
    weights = np.asarray(weights, dtype=np.float64)
    A_mix = np.asarray(A_mix, dtype=np.float64)
    chosen = resolve_backend(backend)
    if chosen == "jax":
        import jax.numpy as jnp

        kernel = _get_jax_kernels()["response"]
        n_pix = weights.shape[0]
        A_j = jnp.asarray(A_mix)
        if n_pix <= _DEFAULT_CHUNK:
            resp = kernel(jnp.asarray(weights), A_j)
            return np.asarray(resp, dtype=np.float64), chosen
        out = np.empty((n_pix, A_mix.shape[1]), dtype=np.float64)

        def dispatch(start, end):
            return kernel(jnp.asarray(weights[start:end]), A_j)

        def write(start, end, chunk):
            out[start:end] = np.asarray(chunk, dtype=np.float64)

        _jax_for_chunks(n_pix, _DEFAULT_CHUNK, dispatch, write)
        return out, chosen
    if chosen == "cupy":
        import cupy as cp

        resp = cp.matmul(cp.asarray(weights), cp.asarray(A_mix))
        return cp.asnumpy(resp), chosen
    return weights @ A_mix, "numpy"


def apply_weights_to_maps(
    weights: np.ndarray,
    maps: np.ndarray,
    backend: str = "auto",
) -> Tuple[np.ndarray, str]:
    """
    ILC map = sum_i w_i(p) * m_i(p).

    Parameters
    ----------
    weights : (N_pix, N_freq)
    maps : (N_freq, N_pix) or (N_pix, N_freq)
        If shape[0] == N_freq and shape[1] == N_pix, treated as (F, P).
        If shape matches weights, treated as (P, F).
    """
    weights = np.asarray(weights, dtype=np.float64)
    maps_pf = _maps_as_pf(weights, maps)
    n_pix = weights.shape[0]
    chosen = resolve_backend(backend)
    if chosen == "jax":
        import jax.numpy as jnp

        kernel = _get_jax_kernels()["apply"]
        if n_pix <= _DEFAULT_CHUNK:
            out = kernel(jnp.asarray(weights), jnp.asarray(maps_pf))
            return np.asarray(out, dtype=np.float64), chosen
        out = np.empty((n_pix,), dtype=np.float64)

        def dispatch(start, end):
            return kernel(jnp.asarray(weights[start:end]), jnp.asarray(maps_pf[start:end]))

        def write(start, end, chunk):
            out[start:end] = np.asarray(chunk, dtype=np.float64)

        _jax_for_chunks(n_pix, _DEFAULT_CHUNK, dispatch, write)
        return out, chosen
    if chosen == "cupy":
        import cupy as cp

        w_g = cp.asarray(weights)
        m_g = cp.asarray(maps_pf)
        out = cp.matmul(w_g[:, None, :], m_g[:, :, None])[:, 0, 0]
        return cp.asnumpy(out), chosen
    return np.sum(weights * maps_pf, axis=1), "numpy"


def ilc_pixel_pipeline(
    cov: np.ndarray,
    A_mix: np.ndarray,
    maps: np.ndarray,
    backend: str = "auto",
    chunk_size: int = _DEFAULT_CHUNK,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Fused cov → weights → response → map combination.

    Parameters
    ----------
    cov : (N_pix, N_freq, N_freq)
    A_mix : (N_freq, N_comp)
    maps : (N_freq, N_pix) or (N_pix, N_freq)

    Returns
    -------
    weights : (N_pix, N_freq)
    response : (N_pix, N_comp)
    combined : (N_pix,)
    backend_used : str
    """
    cov = np.asarray(cov, dtype=np.float64)
    A_mix = np.asarray(A_mix, dtype=np.float64)
    n_pix, n_freq, _ = cov.shape
    maps_pf = _maps_as_pf_shapes(n_pix, n_freq, maps)
    chosen = resolve_backend(backend)
    if chosen == "jax":
        import jax.numpy as jnp

        kernel = _get_jax_kernels()["pipeline"]
        A_j = jnp.asarray(A_mix)
        n_comp = A_mix.shape[1]
        if n_pix <= chunk_size:
            w, resp, comb = kernel(jnp.asarray(cov), A_j, jnp.asarray(maps_pf))
            return (
                np.asarray(w, dtype=np.float64),
                np.asarray(resp, dtype=np.float64),
                np.asarray(comb, dtype=np.float64),
                chosen,
            )
        w_out = np.empty((n_pix, n_freq), dtype=np.float64)
        r_out = np.empty((n_pix, n_comp), dtype=np.float64)
        c_out = np.empty((n_pix,), dtype=np.float64)

        def dispatch(start, end):
            return kernel(
                jnp.asarray(cov[start:end]),
                A_j,
                jnp.asarray(maps_pf[start:end]),
            )

        def write(start, end, result):
            w, resp, comb = result
            w_out[start:end] = np.asarray(w, dtype=np.float64)
            r_out[start:end] = np.asarray(resp, dtype=np.float64)
            c_out[start:end] = np.asarray(comb, dtype=np.float64)

        _jax_for_chunks(n_pix, chunk_size, dispatch, write)
        return w_out, r_out, c_out, chosen

    w, used = compute_ilc_weights_from_cov(cov, A_mix, backend=chosen)
    resp, _ = ilc_response(w, A_mix, backend="numpy")
    comb, _ = apply_weights_to_maps(w, maps_pf, backend="numpy")
    return w, resp, comb, used


def ilc_pixel_pipeline_from_pairs(
    pair_maps,
    n_freq: int,
    A_mix: np.ndarray,
    maps: np.ndarray,
    backend: str = "auto",
    chunk_size: int = _DEFAULT_CHUNK,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Fused pair-maps → unpack → weights → response → combined map."""
    n_pairs = n_freq * (n_freq + 1) // 2
    if len(pair_maps) != n_pairs:
        raise ValueError(
            f"expected {n_pairs} pair maps for n_freq={n_freq}, got {len(pair_maps)}"
        )
    packed = np.ascontiguousarray(_stack_pair_maps(pair_maps))
    A_mix = np.asarray(A_mix, dtype=np.float64)
    n_pix = packed.shape[0]
    maps_pf = _maps_as_pf_shapes(n_pix, n_freq, maps)
    chosen = resolve_backend(backend)
    if chosen == "jax":
        import jax.numpy as jnp

        kernel = _get_jax_kernels()["packed_pipeline"]
        idx = jnp.asarray(pair_index_matrix(n_freq))
        A_j = jnp.asarray(A_mix)
        n_comp = A_mix.shape[1]
        if n_pix <= chunk_size:
            w, resp, comb = kernel(jnp.asarray(packed), A_j, jnp.asarray(maps_pf), idx)
            return (
                np.asarray(w, dtype=np.float64),
                np.asarray(resp, dtype=np.float64),
                np.asarray(comb, dtype=np.float64),
                chosen,
            )
        w_out = np.empty((n_pix, n_freq), dtype=np.float64)
        r_out = np.empty((n_pix, n_comp), dtype=np.float64)
        c_out = np.empty((n_pix,), dtype=np.float64)

        def dispatch(start, end):
            return kernel(
                jnp.asarray(packed[start:end]),
                A_j,
                jnp.asarray(maps_pf[start:end]),
                idx,
            )

        def write(start, end, result):
            w, resp, comb = result
            w_out[start:end] = np.asarray(w, dtype=np.float64)
            r_out[start:end] = np.asarray(resp, dtype=np.float64)
            c_out[start:end] = np.asarray(comb, dtype=np.float64)

        _jax_for_chunks(n_pix, chunk_size, dispatch, write)
        return w_out, r_out, c_out, chosen
    cov = packed[:, pair_index_matrix(n_freq)]
    return ilc_pixel_pipeline(cov, A_mix, maps_pf, backend=chosen, chunk_size=chunk_size)


def env_backend_override() -> Optional[str]:
    """Optional override from PYILC_BACKEND environment variable."""
    v = os.environ.get("PYILC_BACKEND", None)
    if v is None or v.strip() == "":
        return None
    return v.strip().lower()
