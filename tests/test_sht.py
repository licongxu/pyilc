"""Parity tests for HEALPix SHTs used by HILC (maps2alms / alm2map).

healpy's default ``iter=3`` analysis is the current pyilc numerical contract.
The ducc0 path must match that contract (and ``iter=0``) to tight float64
tolerance. Expected values come from healpy, not a reimplementation.
"""
from __future__ import annotations

import numpy as np
import pytest
import healpy as hp

from pyilc.sht import alm2map, available_sht, map2alm, resolve_sht_backend


def _require_ducc0():
    info = available_sht()
    assert info["ducc0"], "ducc0 is required on this host"


def test_auto_prefers_ducc0_when_installed():
    """CPU fallback: with no CUDA device, auto is ducc0.

    On this host a CUDA device is visible, so auto is the GMaster GPU path
    (see test_sht_gmaster.py). ducc0 stays selectable either way.
    """
    _require_ducc0()
    from pyilc.sht import _gmaster_cuda_available

    if _gmaster_cuda_available():
        assert resolve_sht_backend("auto") == "gmaster"
    else:
        assert resolve_sht_backend("auto") == "ducc0"
    assert resolve_sht_backend("ducc0") == "ducc0"


@pytest.mark.parametrize("niter", [0, 3])
def test_map2alm_ducc0_matches_healpy(niter):
    _require_ducc0()
    nside, lmax = 32, 64
    rng = np.random.default_rng(0)
    m = rng.standard_normal(12 * nside**2)
    a_hp = hp.map2alm(m, lmax=lmax, iter=niter)
    a_d, used = map2alm(m, lmax=lmax, niter=niter, backend="ducc0")
    assert used == "ducc0"
    assert a_d.shape == a_hp.shape
    np.testing.assert_allclose(a_d, a_hp, rtol=1e-10, atol=1e-10)


def test_alm2map_ducc0_matches_healpy():
    _require_ducc0()
    nside, lmax = 32, 64
    rng = np.random.default_rng(1)
    nalm = hp.Alm.getsize(lmax)
    alm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)).astype(np.complex128)
    m_hp = hp.alm2map(alm, nside=nside, lmax=lmax)
    m_d, used = alm2map(alm, nside=nside, lmax=lmax, backend="ducc0")
    assert used == "ducc0"
    np.testing.assert_allclose(m_d, m_hp, rtol=1e-9, atol=1e-9)


def test_bandlimited_roundtrip_close():
    _require_ducc0()
    nside, lmax = 32, 48
    rng = np.random.default_rng(2)
    nalm = hp.Alm.getsize(lmax)
    alm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)).astype(np.complex128)
    m, _ = alm2map(alm, nside=nside, lmax=lmax, backend="ducc0")
    a_back, _ = map2alm(m, lmax=lmax, niter=3, backend="ducc0")
    a_hp = hp.map2alm(m, lmax=lmax, iter=3)
    np.testing.assert_allclose(a_back, a_hp, rtol=1e-10, atol=1e-10)
