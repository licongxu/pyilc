"""Time the shipped pyilc SHT functions: GMaster GPU versus ducc0 CPU.

Warm up once, then time three repeats. Prints median wall time and the
relative rms of the GPU transform against healpy on the maps that were timed.
"""
from __future__ import annotations

import time

import numpy as np
import healpy as hp

from pyilc.sht import alm2map, last_sht_devices, map2alm


def _rel_rms(got, ref) -> float:
    got = np.asarray(got)
    ref = np.asarray(ref)
    den = np.sqrt(np.mean(np.abs(ref) ** 2))
    return float(np.sqrt(np.mean(np.abs(got - ref) ** 2)) / den)


def _times(fn, repeats: int) -> list[float]:
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def _one(nside: int, lmax: int, repeats: int = 3) -> None:
    rng = np.random.default_rng(nside)
    m = rng.standard_normal(12 * nside * nside)
    nalm = hp.Alm.getsize(lmax)
    alm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)).astype(np.complex128)
    alm[hp.Alm.getidx(lmax, np.arange(lmax + 1), 0)].imag = 0.0

    # warmup
    a_g, used_a = map2alm(m, lmax=lmax, niter=3, backend="gmaster")
    map2alm(m, lmax=lmax, niter=3, backend="ducc0")
    m_g, used_s = alm2map(alm, nside=nside, lmax=lmax, backend="gmaster")
    alm2map(alm, nside=nside, lmax=lmax, backend="ducc0")

    gpu_a = _times(lambda: map2alm(m, lmax=lmax, niter=3, backend="gmaster"), repeats)
    cpu_a = _times(lambda: map2alm(m, lmax=lmax, niter=3, backend="ducc0"), repeats)
    gpu_s = _times(lambda: alm2map(alm, nside=nside, lmax=lmax, backend="gmaster"), repeats)
    cpu_s = _times(lambda: alm2map(alm, nside=nside, lmax=lmax, backend="ducc0"), repeats)

    a_hp = hp.map2alm(m, lmax=lmax, iter=3)
    m_hp = hp.alm2map(alm, nside=nside, lmax=lmax)
    med = lambda xs: float(np.median(xs))
    print(
        f"nside={nside} lmax={lmax} map2alm_niter=3 "
        f"gpu_median_s={med(gpu_a):.6f} cpu_median_s={med(cpu_a):.6f} "
        f"gpu_times={gpu_a} cpu_times={cpu_a} "
        f"rel_rms_vs_healpy={_rel_rms(a_g, a_hp):.3e} backend={used_a} devices={last_sht_devices()}",
        flush=True,
    )
    print(
        f"nside={nside} lmax={lmax} alm2map "
        f"gpu_median_s={med(gpu_s):.6f} cpu_median_s={med(cpu_s):.6f} "
        f"gpu_times={gpu_s} cpu_times={cpu_s} "
        f"rel_rms_vs_healpy={_rel_rms(m_g, m_hp):.3e} backend={used_s} devices={last_sht_devices()}",
        flush=True,
    )
    assert used_a == "gmaster" and used_s == "gmaster"
    assert med(gpu_a) < med(cpu_a), (med(gpu_a), med(cpu_a))
    assert med(gpu_s) < med(cpu_s), (med(gpu_s), med(cpu_s))


def main() -> None:
    # nside 1024 is the smallest size where both transforms beat 192-thread ducc0.
    # At nside 512 the synthesis march is under a millisecond and the float64 host
    # copy ties ducc0, so that size is not the speed gate. nside 2048 is the
    # production resolution, at lmax = 2*nside and at the full 3*nside-1 band limit.
    _one(1024, 2048)
    _one(2048, 4096)
    _one(2048, 3 * 2048 - 1)


if __name__ == "__main__":
    main()
