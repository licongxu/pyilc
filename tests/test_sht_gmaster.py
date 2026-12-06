"""GMaster GPU SHT against healpy.

The shipped functions are ``pyilc.sht.map2alm`` / ``alm2map`` with
``backend='gmaster'``. Expected values come from healpy. Relative rms is
``sqrt(mean(|a-b|^2)) / sqrt(mean(|b|^2))`` with healpy as ``b``.
"""
from __future__ import annotations

import numpy as np
import pytest
import healpy as hp

from pyilc.sht import alm2map, alm2maps, available_sht, last_sht_devices, map2alm, map2alms, resolve_sht_backend


def _rel_rms(got, ref) -> float:
    got = np.asarray(got)
    ref = np.asarray(ref)
    den = np.sqrt(np.mean(np.abs(ref) ** 2))
    assert den > 0.0
    return float(np.sqrt(np.mean(np.abs(got - ref) ** 2)) / den)


def _require_gmaster():
    info = available_sht()
    assert info["gmaster"], "GMaster on a CUDA device is required"
    assert resolve_sht_backend("gmaster") == "gmaster"


def _assert_cuda(used: str):
    assert used == "gmaster"
    devices = last_sht_devices()
    assert devices, "GMaster path did not record a device"
    assert any(getattr(device, "platform", None) == "gpu" for device in devices), devices
    import gmaster
    from gmaster._sht import healpix as hpsh

    assert gmaster.latitudinal_method() == "march"
    assert gmaster.nmt_params.sht_calculator == "jax-matrix"
    # nside 2048 full band is L=6144. Below this the Jacobi loop is eager and the GPU sits idle.
    assert hpsh._MARCH_TRACED_MAX_L >= 6144


def _polar_rel(got, ref, nside) -> float:
    z = np.abs(hp.pix2vec(nside, np.arange(np.asarray(ref).size))[2])
    cap = z > 0.98
    assert int(cap.sum()) > 0
    return _rel_rms(np.asarray(got)[cap], np.asarray(ref)[cap])


@pytest.mark.parametrize("nside,lmax", [(32, 64), (128, 256), (2048, 4096), (2048, 6143)])
@pytest.mark.parametrize("niter", [0, 3])
def test_map2alm_gmaster_matches_healpy(nside, lmax, niter):
    _require_gmaster()
    rng = np.random.default_rng(10 + nside + niter)
    m = rng.standard_normal(12 * nside * nside)
    ref = hp.map2alm(m, lmax=lmax, iter=niter)
    got, used = map2alm(m, lmax=lmax, niter=niter, backend="gmaster")
    _assert_cuda(used)
    assert got.shape == ref.shape
    rms = _rel_rms(got, ref)
    assert rms <= 1e-4, f"map2alm nside={nside} lmax={lmax} niter={niter} rel_rms={rms:.3e}"


@pytest.mark.parametrize("nside,lmax", [(32, 64), (128, 256), (2048, 4096), (2048, 6143)])
def test_alm2map_gmaster_matches_healpy(nside, lmax):
    _require_gmaster()
    rng = np.random.default_rng(20 + nside)
    nalm = hp.Alm.getsize(lmax)
    alm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)).astype(np.complex128)
    alm[hp.Alm.getidx(lmax, np.arange(lmax + 1), 0)].imag = 0.0
    ref = hp.alm2map(alm, nside=nside, lmax=lmax)
    got, used = alm2map(alm, nside=nside, lmax=lmax, backend="gmaster")
    _assert_cuda(used)
    rms = _rel_rms(got, ref)
    polar = _polar_rel(got, ref, nside)
    assert rms <= 1e-4, f"alm2map nside={nside} lmax={lmax} rel_rms={rms:.3e} polar={polar:.3e}"
    assert polar <= 1e-4, f"polar cap nside={nside} lmax={lmax} rel_rms={polar:.3e}"


@pytest.mark.parametrize("nside,lmax", [(32, 48), (128, 192), (2048, 3072)])
def test_bandlimited_roundtrip_gmaster_matches_healpy(nside, lmax):
    """Synthesis then analysis with 3 iterations, compared with the same healpy round trip."""
    _require_gmaster()
    rng = np.random.default_rng(30 + nside)
    nalm = hp.Alm.getsize(lmax)
    alm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)).astype(np.complex128)
    alm[hp.Alm.getidx(lmax, np.arange(lmax + 1), 0)].imag = 0.0
    m_g, used_s = alm2map(alm, nside=nside, lmax=lmax, backend="gmaster")
    a_g, used_a = map2alm(m_g, lmax=lmax, niter=3, backend="gmaster")
    _assert_cuda(used_s)
    _assert_cuda(used_a)
    m_h = hp.alm2map(alm, nside=nside, lmax=lmax)
    a_h = hp.map2alm(m_h, lmax=lmax, iter=3)
    rms = _rel_rms(a_g, a_h)
    assert rms <= 1e-4, f"round trip nside={nside} lmax={lmax} rel_rms={rms:.3e}"


def test_unseen_pixels_match_healpy():
    """HEALPix UNSEEN must be dropped before the GPU transform, without copying a clean map."""
    _require_gmaster()
    nside, lmax = 32, 64
    m = np.ones(12 * nside * nside, dtype=np.float64)
    m[::10] = hp.UNSEEN
    got, used = map2alm(m, lmax=lmax, niter=0, backend="gmaster")
    _assert_cuda(used)
    ref = hp.map2alm(m, lmax=lmax, iter=0)
    rms = _rel_rms(got, ref)
    assert rms <= 1e-4, f"UNSEEN map2alm rel_rms={rms:.3e}"


@pytest.mark.parametrize("nside,lmax", [(128, 256), (512, 1024)])
def test_paired_transforms_match_healpy(nside, lmax):
    """Two maps share one march. Both results match healpy.

    The paired synthesis is bit-identical to two separate marches. The paired
    analysis changes the theta-sum order and can differ in the last digits.
    """
    _require_gmaster()
    rng = np.random.default_rng(40 + nside)
    m0 = rng.standard_normal(12 * nside * nside)
    m1 = rng.standard_normal(12 * nside * nside)
    got, used = map2alms([m0, m1], lmax=lmax, niter=3, backend="gmaster")
    _assert_cuda(used)
    for m, a in ((m0, got[0]), (m1, got[1])):
        ref = hp.map2alm(m, lmax=lmax, iter=3)
        rms = _rel_rms(a, ref)
        assert rms <= 1e-4, f"paired map2alm nside={nside} rel_rms={rms:.3e}"
    nalm = hp.Alm.getsize(lmax)
    a0 = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)).astype(np.complex128)
    a1 = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)).astype(np.complex128)
    for alm in (a0, a1):
        alm[hp.Alm.getidx(lmax, np.arange(lmax + 1), 0)].imag = 0.0
    syn, used_s = alm2maps([a0, a1], nside=nside, lmax=lmax, backend="gmaster")
    _assert_cuda(used_s)
    for alm, m in ((a0, syn[0]), (a1, syn[1])):
        ref = hp.alm2map(alm, nside=nside, lmax=lmax)
        rms = _rel_rms(m, ref)
        polar = _polar_rel(m, ref, nside)
        assert rms <= 1e-4 and polar <= 1e-4, (
            f"paired alm2map nside={nside} rel_rms={rms:.3e} polar={polar:.3e}"
        )


def test_gmaster_smooth_matches_healpy_and_cpu_stays_healpy():
    """Gaussian smoothing uses GMaster only when that backend is selected."""
    from pyilc.wavelets import smooth_map_with_gaussbeam

    class Info:
        work_in_healpix = True
        sht_backend = "healpy"

    rng = np.random.default_rng(7)
    sky = rng.standard_normal(12 * 64 * 64)
    fwhm = np.radians(30.0 / 60.0)
    cpu = smooth_map_with_gaussbeam(sky, Info(), fwhm)
    ref = hp.smoothing(sky, fwhm=fwhm)
    assert np.allclose(cpu, ref)

    _require_gmaster()
    Info.sht_backend = "gmaster"
    gpu = smooth_map_with_gaussbeam(sky, Info(), fwhm)
    rms = _rel_rms(gpu, ref)
    assert rms <= 1e-4, f"smooth rel_rms={rms:.3e}"
