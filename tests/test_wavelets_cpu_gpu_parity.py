"""
Parity tests for Wavelets construction (CPU) and integration of the GPU
weight path through scale_info.weights_from_covmat_at_scale_j scaffolding.

Full-sky NILC with healpy SHTs remains CPU-bound (healpy has no CUDA path);
the accelerated kernel is the per-pixel constrained-ILC weight solve.
"""
from __future__ import annotations

import numpy as np
import pytest

from pyilc.wavelets import Wavelets
from pyilc.ilc_linalg import (
    apply_weights_to_maps,
    assemble_cov_from_pair_maps,
    available_backends,
    compute_ilc_weights_from_cov,
    compute_ilc_weights_from_pair_maps,
    ilc_pixel_pipeline,
    ilc_pixel_pipeline_from_pairs,
    ilc_response,
)


def test_gaussian_needlet_partition_of_unity():
    wv = Wavelets(N_scales=6, ELLMAX=512, tol=1e-6, taper_width=0)
    fwhm = np.array([300.0, 120.0, 60.0, 30.0, 15.0])
    ell, filts = wv.GaussianNeedlets(FWHM_arcmin=fwhm)
    assert ell.shape[0] == 513
    assert filts.shape == (6, 513)
    assert np.max(np.abs(np.sum(filts**2, axis=0) - 1.0)) < 1e-6


def test_tophat_harmonic_partition_of_unity():
    wv = Wavelets(N_scales=5, ELLMAX=200, tol=1e-6, taper_width=0)
    bins = [0, 40, 80, 120, 160, 201]
    ell, filts = wv.TopHatHarmonic(bins)
    assert filts.shape[0] == 5
    assert np.max(np.abs(np.sum(filts**2, axis=0) - 1.0)) < 1e-6


def _require_jax():
    backends = available_backends()
    assert backends["jax"], "JAX is required on this GPU host; skipping is a fail"
    return backends


def test_assemble_cov_from_pair_maps_tiny_literal():
    # Upper-tri pair maps in wavelets order: 00, 01, 11
    p00 = np.array([1.0, 10.0])
    p01 = np.array([0.5, 1.5])
    p11 = np.array([2.0, 20.0])
    cov = assemble_cov_from_pair_maps([p00, p01, p11], n_freq=2)
    expected = np.array(
        [
            [[1.0, 0.5], [0.5, 2.0]],
            [[10.0, 1.5], [1.5, 20.0]],
        ]
    )
    np.testing.assert_allclose(cov, expected)


def test_end_to_end_weight_pipeline_cpu_gpu():
    """Simulate the stack assembled inside weights_from_covmat_at_scale_j."""
    n_pix, n_freq, n_comp = 2048, 6, 2
    rng = np.random.default_rng(42)
    X = rng.standard_normal((n_pix, n_freq, n_freq))
    cov_pff = X @ np.transpose(X, (0, 2, 1)) + n_freq * np.eye(n_freq)
    A = rng.standard_normal((n_freq, n_comp))
    A[:, 0] = np.abs(A[:, 0]) + 0.3

    w_cpu, _ = compute_ilc_weights_from_cov(cov_pff, A, backend="numpy")
    _require_jax()
    w_gpu, used = compute_ilc_weights_from_cov(cov_pff, A, backend="jax")
    assert used == "jax"
    np.testing.assert_allclose(w_gpu, w_cpu, rtol=1e-9, atol=1e-9)
    resp, rused = ilc_response(w_gpu, A, backend="jax")
    assert rused == "jax"
    assert np.max(np.abs(resp[:, 0] - 1.0)) < 1e-8
    assert np.max(np.abs(resp[:, 1:])) < 1e-8


def test_pipeline_from_frequency_pair_maps_gpu_vs_cpu():
    """
    Start from frequency-pair maps in the layout wavelets actually builds
    (upper-tri order 00, 01, ..., FF) and check GPU vs CPU weights + map.
    """
    n_pix, n_freq, n_comp = 4096, 5, 2
    rng = np.random.default_rng(99)
    X = rng.standard_normal((n_pix, n_freq, n_freq))
    cov_pff = X @ np.transpose(X, (0, 2, 1)) + n_freq * np.eye(n_freq)
    pair_maps = []
    for a in range(n_freq):
        for b in range(a, n_freq):
            pair_maps.append(cov_pff[:, a, b].copy())
    cov_assembled = assemble_cov_from_pair_maps(pair_maps, n_freq)
    np.testing.assert_allclose(cov_assembled, cov_pff)
    A = rng.standard_normal((n_freq, n_comp))
    A[:, 0] = np.abs(A[:, 0]) + 0.4
    maps_fp = rng.standard_normal((n_freq, n_pix))

    w_cpu, _ = compute_ilc_weights_from_cov(cov_assembled, A, backend="numpy")
    combined_cpu, _ = apply_weights_to_maps(w_cpu, maps_fp, backend="numpy")
    _require_jax()
    w_gpu, resp, combined_gpu, used = ilc_pixel_pipeline(
        cov_assembled, A, maps_fp, backend="jax"
    )
    assert used == "jax"
    np.testing.assert_allclose(w_gpu, w_cpu, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(resp[:, 0], 1.0, atol=1e-8)
    np.testing.assert_allclose(resp[:, 1:], 0.0, atol=1e-8)
    np.testing.assert_allclose(combined_gpu, combined_cpu, rtol=1e-9, atol=1e-9)
    w_pairs, used_pairs = compute_ilc_weights_from_pair_maps(
        pair_maps, n_freq, A, backend="jax"
    )
    assert used_pairs == "jax"
    np.testing.assert_allclose(w_pairs, w_cpu, rtol=1e-9, atol=1e-9)
    w_p, r_p, c_p, used_p = ilc_pixel_pipeline_from_pairs(
        pair_maps, n_freq, A, maps_fp, backend="jax"
    )
    assert used_p == "jax"
    np.testing.assert_allclose(w_p, w_cpu, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(c_p, combined_cpu, rtol=1e-9, atol=1e-9)
    w_auto, used_auto = compute_ilc_weights_from_cov(cov_assembled, A, backend="auto")
    assert used_auto == "jax"
    np.testing.assert_allclose(w_auto, w_cpu, rtol=1e-9, atol=1e-9)


def test_wavelets_uses_direct_pff_assembly_and_gpu_apply():
    """Shipped NILC covmat/apply path must call the GPU linalg units."""
    import inspect
    from pyilc.wavelets import scale_info

    wsrc = inspect.getsource(scale_info.weights_from_covmat_at_scale_j)
    asrc = inspect.getsource(scale_info.ILC_at_scale_j)
    assert "compute_ilc_weights_from_pair_maps" in wsrc
    assert "ilc_response" in wsrc
    assert "apply_weights_to_maps" in asrc
    assert "np.transpose(covmat_temp_sliced, (2, 1, 0))" not in wsrc
    assert "np.einsum" not in wsrc
    assert "ILC_map_temp +=" not in asrc
