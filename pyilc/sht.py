"""
HEALPix spherical harmonic transforms for HILC / NILC.

Three backends share one seam:

* ``gmaster`` — GPU path. When a CUDA device is visible this is the ``auto``
  choice. It calls GMaster's public ``map2alm`` / ``alm2map`` and pins the
  difference-form Wigner-d march (``set_latitudinal_method("march")``). A plain
  three-term recurrence amplifies rounding near the poles; the difference form
  injects that error at the step size instead. ``auto`` inside GMaster would
  switch to divide-and-conquer at L >= 6144, the full band limit of nside 2048,
  so the march is pinned for every pyilc GPU transform. The march keeps the
  Wigner-d row in registers; the precomputed Legendre band is the memory-bound
  alternative and is not used. Several maps on one geometry share that march
  (``map2alms`` / ``alm2maps``), and the Jacobi loop is one GPU program out to
  L = 8192 so the host is not sitting between iterations.
* ``ducc0`` — CPU path. Matches healpy ``map2alm(..., iter=niter)`` / ``alm2map``
  to ~1e-10.
* ``healpy`` — CPU reference.

torch-harmonics is equiangular (not HEALPix) and is not used.

Public functions: :func:`map2alm`, :func:`alm2map`.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

_GEOM_CACHE: dict = {}
_GM_CACHE: dict = {}
_BACKEND_CACHE: dict = {}
_LAST_SHT_DEVICES: tuple = ()
_MARCH_PINNED = False


def _ducc0_available() -> bool:
    try:
        import ducc0  # noqa: F401
        return True
    except Exception:
        return False


def _gmaster_cuda_available() -> bool:
    try:
        import jax
        from gmaster._sht.cuda_gpu import on_cuda_gpu

        return bool(on_cuda_gpu(jax.devices()))
    except Exception:
        return False


def last_sht_devices() -> tuple:
    """Devices that held the most recent GMaster transform result."""
    return _LAST_SHT_DEVICES


def available_sht() -> dict:
    return {
        "healpy": True,
        "ducc0": _ducc0_available(),
        "gmaster": _gmaster_cuda_available(),
        "auto": resolve_sht_backend("auto"),
    }


def resolve_sht_backend(backend: str = "auto") -> str:
    backend = (backend or "auto").lower().strip()
    env = os.environ.get("PYILC_SHT_BACKEND", "").strip().lower()
    # Key auto on the env override so a later PYILC_SHT_BACKEND change is honoured.
    key = ("auto", env) if backend == "auto" else backend
    if key in _BACKEND_CACHE:
        return _BACKEND_CACHE[key]
    requested = env if backend == "auto" and env else backend
    if requested == "auto":
        if _gmaster_cuda_available():
            chosen = "gmaster"
        elif _ducc0_available():
            chosen = "ducc0"
        else:
            chosen = "healpy"
    elif requested == "gmaster":
        if not _gmaster_cuda_available():
            raise ImportError(
                "backend='gmaster' requested but GMaster has no visible CUDA device"
            )
        chosen = "gmaster"
    elif requested == "ducc0":
        if not _ducc0_available():
            raise ImportError("backend='ducc0' requested but ducc0 is not importable")
        chosen = "ducc0"
    elif requested == "healpy":
        chosen = "healpy"
    else:
        raise ValueError(
            f"Unknown SHT backend {backend!r}; choose auto/gmaster/ducc0/healpy"
        )
    _BACKEND_CACHE[key] = chosen
    return chosen


def _geom(nside: int) -> dict:
    if nside not in _GEOM_CACHE:
        import ducc0

        _GEOM_CACHE[nside] = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    return _GEOM_CACHE[nside]


def _nside_of(m: np.ndarray) -> int:
    npix = int(np.asarray(m).reshape(-1).shape[0])
    nside = int(np.round(np.sqrt(npix / 12.0)))
    if 12 * nside * nside != npix:
        raise ValueError(f"map length {npix} is not 12 nside^2")
    return nside


def _as_float64_map(m: np.ndarray) -> np.ndarray:
    """Float64 map with HEALPix UNSEEN zeroed. A clean array is not copied.

    Copying a nside-2048 map is ~400 MB. That host copy, not the march, was
    most of the idle time between GPU kernels.
    """
    import healpy as hp

    if np.ma.isMaskedArray(m):
        return np.ascontiguousarray(np.ma.filled(m, 0.0), dtype=np.float64)
    m = np.asarray(m)
    if m.dtype != np.float64 or not getattr(m, "flags", None) or not m.flags.c_contiguous:
        m = np.ascontiguousarray(m, dtype=np.float64)
    if np.any(m == hp.UNSEEN):
        m = np.array(m, dtype=np.float64, copy=True)
        m[m == hp.UNSEEN] = 0.0
    return m


def _analysis_ducc(m: np.ndarray, lmax: int, nthreads: int) -> np.ndarray:
    import ducc0

    nside = _nside_of(m)
    g = _geom(nside)
    mmap = np.ascontiguousarray(m, dtype=np.float64).reshape(1, -1)
    alm = ducc0.sht.experimental.adjoint_synthesis(
        map=mmap, lmax=int(lmax), mmax=int(lmax), spin=0, nthreads=int(nthreads), **g
    )
    return alm[0] * (4.0 * np.pi / m.size)


def _synth_ducc(alm: np.ndarray, nside: int, lmax: int, nthreads: int) -> np.ndarray:
    import ducc0

    g = _geom(nside)
    mmap = ducc0.sht.experimental.synthesis(
        alm=np.ascontiguousarray(alm, dtype=np.complex128).reshape(1, -1),
        lmax=int(lmax),
        mmax=int(lmax),
        spin=0,
        nthreads=int(nthreads),
        **g,
    )
    return mmap[0]


def _map2alm_ducc(m: np.ndarray, lmax: int, niter: int, nthreads: int) -> np.ndarray:
    m = _as_float64_map(m)
    nside = _nside_of(m)
    alm = _analysis_ducc(m, lmax, nthreads)
    for _ in range(int(niter)):
        alm = alm + _analysis_ducc(m - _synth_ducc(alm, nside, lmax, nthreads), lmax, nthreads)
    return alm


def _alm2map_ducc(alm: np.ndarray, nside: int, lmax: int, nthreads: int) -> np.ndarray:
    return _synth_ducc(np.asarray(alm, dtype=np.complex128), int(nside), int(lmax), nthreads)


def _pin_difference_form() -> None:
    """Pin the difference-form march on one GPU.

    ``latitudinal_method='march'`` is the finite-difference Wigner-d march: the
    plain three-term recurrence amplifies rounding near the poles, and this form
    injects that error at the step size. ``sht_calculator='jax-matrix'`` keeps
    the full order range on one device. The default ``'jax'`` calculator splits
    L >= 2048 across GPUs, and that split cannot run the march (it falls through
    to the recurrence, which also needs JAX x64).
    """
    global _MARCH_PINNED
    if _MARCH_PINNED:
        return
    import jax
    import gmaster

    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "GPU SHT needs JAX_ENABLE_X64=1 set before jax is imported. "
            "The float32 JAX wrapper exceeds relative rms 1e-4 against healpy above nside 128."
        )
    if gmaster.latitudinal_method() != "march":
        gmaster.set_latitudinal_method("march")
    if gmaster.nmt_params.sht_calculator != "jax-matrix":
        gmaster.set_sht_calculator("jax-matrix")
    # Read at call time. Importing gmaster before pyilc freezes the default 768
    # into this global and leaves nside >= 512 as eager host dispatches.
    from gmaster._sht import healpix as hpsh

    cap = int(os.environ.get("GMASTER_MARCH_TRACED_MAX_L", "8192"))
    if hpsh._MARCH_TRACED_MAX_L < cap:
        hpsh._MARCH_TRACED_MAX_L = cap
    _MARCH_PINNED = True


def _gm_infos(nside: int, lmax: int):
    key = (int(nside), int(lmax))
    cached = _GM_CACHE.get(key)
    if cached is None:
        import gmaster

        cached = (
            gmaster.NmtMapInfo(None, (12 * key[0] * key[0],)),
            gmaster.NmtAlmInfo(key[1]),
        )
        _GM_CACHE[key] = cached
    return cached


def _host_from_gpu(array) -> np.ndarray:
    """Copy a transform result to the host. Refuse a result that is not on a GPU."""
    global _LAST_SHT_DEVICES
    import jax

    array = jax.block_until_ready(array)
    devices = tuple(array.devices())
    if not any(getattr(device, "platform", None) == "gpu" for device in devices):
        raise RuntimeError(
            f"GMaster SHT did not run on a CUDA device (devices={devices})"
        )
    _LAST_SHT_DEVICES = devices
    return np.asarray(array)


def _launch_map2alm(m: np.ndarray, lmax: int, niter: int):
    """Queue one analysis. The caller pulls the result with ``_complex_host``."""
    import jax
    import gmaster

    _pin_difference_form()
    m = _as_float64_map(m)
    nside = _nside_of(m)
    map_info, alm_info = _gm_infos(nside, lmax)
    maps = jax.device_put(m.reshape(1, -1), jax.devices("gpu")[0])
    return gmaster.map2alm(maps, 0, map_info, alm_info, n_iter=int(niter))


def _map2alm_gmaster(m: np.ndarray, lmax: int, niter: int) -> np.ndarray:
    return _complex_host(_launch_map2alm(m, lmax, niter)[0])


def _pack_alm(alm: np.ndarray, nside: int, lmax: int) -> np.ndarray:
    map_info, alm_info = _gm_infos(nside, lmax)
    del map_info
    packed = np.ascontiguousarray(np.asarray(alm, dtype=np.complex128).reshape(-1))
    if packed.shape[0] != alm_info.nelem:
        raise ValueError(
            f"alm length {packed.shape[0]} != {(lmax + 1) * (lmax + 2) // 2} for lmax={lmax}"
        )
    return packed


def _launch_alm2map(packed: np.ndarray, nside: int, lmax: int):
    import jax
    import gmaster

    _pin_difference_form()
    map_info, alm_info = _gm_infos(nside, lmax)
    device_alm = jax.device_put(packed.reshape(1, -1), jax.devices("gpu")[0])
    return gmaster.alm2map(device_alm, 0, map_info, alm_info)


def _alm2map_gmaster(alm: np.ndarray, nside: int, lmax: int) -> np.ndarray:
    packed = _pack_alm(alm, nside, lmax)
    return _real_host(_launch_alm2map(packed, nside, lmax)[0])


def _complex_host(array) -> np.ndarray:
    return np.ascontiguousarray(_host_from_gpu(array), dtype=np.complex128)


def _real_host(array) -> np.ndarray:
    return np.ascontiguousarray(_host_from_gpu(array), dtype=np.float64)


def _map2alms_gmaster(maps: list, lmax: int, niter: int) -> list:
    """Several spin-0 analyses. Adjacent maps on one nside share one Wigner-d march.

    The recurrence depends only on (ell, m, theta). A second map adds emit FMAs
    on that same row instead of a second pass over it, so two analyses cost
    about one. ``map2alm_pair`` returns None when the geometry cannot share a
    pass; those maps fall back to one call each.
    """
    import jax
    from gmaster.utils import map2alm_pair

    _pin_difference_form()
    dev = jax.devices("gpu")[0]
    # Dispatch every transform before the first host copy, so a copy does not
    # stall the next march. Pulling one result still lets the next one run.
    pending = []
    i = 0
    while i < len(maps):
        nside = _nside_of(maps[i])
        if i + 1 < len(maps) and _nside_of(maps[i + 1]) == nside:
            map_info, alm_info = _gm_infos(nside, lmax)
            paired = map2alm_pair(
                jax.device_put(maps[i].reshape(1, -1), dev),
                jax.device_put(maps[i + 1].reshape(1, -1), dev),
                map_info,
                alm_info,
                n_iter=int(niter),
            )
            if paired is not None:
                pending.append(paired[0][0])
                pending.append(paired[1][0])
                i += 2
                continue
        pending.append(_launch_map2alm(maps[i], lmax, niter)[0])
        i += 1
    return [_complex_host(alm) for alm in pending]


def _alm2maps_gmaster(alms: list, nside: int, lmax: int) -> list:
    """Several spin-0 syntheses. Pairs share one march; a lone alm uses ``alm2map``."""
    import jax
    from gmaster._sht.healpix import _alm2map_core_pallas_pair

    _pin_difference_form()
    dev = jax.devices("gpu")[0]
    L = int(lmax) + 1
    packed = []
    for alm in alms:
        row = np.ascontiguousarray(np.asarray(alm, dtype=np.complex128).reshape(-1))
        if row.shape[0] != (L * (L + 1)) // 2:
            raise ValueError(
                f"alm length {row.shape[0]} != {(L * (L + 1)) // 2} for lmax={lmax}"
            )
        packed.append(row)
    # Same as the analysis batch: queue every synthesis, then copy. The
    # device-to-host copy of one map then overlaps the next march.
    pending = []
    i = 0
    while i < len(packed):
        if i + 1 < len(packed):
            syn_a, syn_b = _alm2map_core_pallas_pair(
                jax.device_put(packed[i].reshape(1, -1), dev),
                jax.device_put(packed[i + 1].reshape(1, -1), dev),
                nside=int(nside),
                L=L,
                L_work=L,
            )
            pending.append(syn_a[0])
            pending.append(syn_b[0])
            i += 2
            continue
        pending.append(_launch_alm2map(packed[i], nside, lmax)[0])
        i += 1
    return [_real_host(mapp) for mapp in pending]


def map2alm(
    m: np.ndarray,
    lmax: int,
    niter: int = 3,
    nthreads: int = 0,
    backend: str = "auto",
) -> Tuple[np.ndarray, str]:
    """Spin-0 map → alm. ``niter`` matches healpy ``map2alm(..., iter=niter)``."""
    chosen = resolve_sht_backend(backend)
    if chosen == "gmaster":
        return _map2alm_gmaster(m, lmax, niter), chosen
    if chosen == "ducc0":
        return _map2alm_ducc(m, lmax, niter, nthreads), chosen
    import healpy as hp

    return hp.map2alm(_as_float64_map(m), lmax=lmax, iter=niter), "healpy"


def alm2map(
    alm: np.ndarray,
    nside: int,
    lmax: Optional[int] = None,
    nthreads: int = 0,
    backend: str = "auto",
) -> Tuple[np.ndarray, str]:
    """Spin-0 alm → map."""
    import healpy as hp

    chosen = resolve_sht_backend(backend)
    if lmax is None:
        lmax = hp.Alm.getlmax(np.asarray(alm).shape[-1])
    if chosen == "gmaster":
        return _alm2map_gmaster(alm, nside, lmax), chosen
    if chosen == "ducc0":
        return _alm2map_ducc(alm, nside, lmax, nthreads), chosen
    return hp.alm2map(alm, nside=nside, lmax=lmax), "healpy"


def map2alms(
    maps,
    lmax: int,
    niter: int = 3,
    nthreads: int = 0,
    backend: str = "auto",
) -> Tuple[list, str]:
    """Spin-0 maps → alms. On the GPU, pairs share one difference-form march."""
    chosen = resolve_sht_backend(backend)
    prepared = [_as_float64_map(m) for m in maps]
    if chosen == "gmaster" and len(prepared) >= 2:
        return _map2alms_gmaster(prepared, lmax, niter), chosen
    return [map2alm(m, lmax=lmax, niter=niter, nthreads=nthreads, backend=chosen)[0] for m in prepared], chosen


def alm2maps(
    alms,
    nside: int,
    lmax: Optional[int] = None,
    nthreads: int = 0,
    backend: str = "auto",
) -> Tuple[list, str]:
    """Spin-0 alms → maps. On the GPU, pairs share one difference-form march."""
    import healpy as hp

    chosen = resolve_sht_backend(backend)
    rows = [np.asarray(a) for a in alms]
    if lmax is None:
        lmax = hp.Alm.getlmax(rows[0].shape[-1])
    if chosen == "gmaster" and len(rows) >= 2:
        return _alm2maps_gmaster(rows, int(nside), int(lmax)), chosen
    return [
        alm2map(a, nside=nside, lmax=lmax, nthreads=nthreads, backend=chosen)[0] for a in rows
    ], chosen


def sht_kwargs_from_info(info=None) -> dict:
    """Read YAML/env SHT knobs off an ILCInfo (with safe defaults)."""
    backend = "auto"
    niter = 3
    nthreads = 0
    if info is not None:
        backend = getattr(info, "sht_backend", "auto") or "auto"
        niter = int(getattr(info, "sht_niter", 3))
        nthreads = int(getattr(info, "sht_nthreads", 0))
    env_iter = os.environ.get("PYILC_SHT_NITER", "").strip()
    if env_iter:
        niter = int(env_iter)
    return {"backend": backend, "niter": niter, "nthreads": nthreads}


def map2alm_info(m: np.ndarray, lmax: int, info=None) -> np.ndarray:
    kw = sht_kwargs_from_info(info)
    a, _ = map2alm(m, lmax=lmax, **kw)
    return a


def alm2map_info(alm: np.ndarray, nside: int, lmax: Optional[int] = None, info=None) -> np.ndarray:
    kw = sht_kwargs_from_info(info)
    kw.pop("niter", None)
    m, _ = alm2map(alm, nside=nside, lmax=lmax, **kw)
    return m


def map2alms_info(maps, lmax: int, info=None) -> list:
    kw = sht_kwargs_from_info(info)
    alms, _ = map2alms(maps, lmax=lmax, **kw)
    return alms


def alm2maps_info(alms, nside: int, lmax: Optional[int] = None, info=None) -> list:
    kw = sht_kwargs_from_info(info)
    kw.pop("niter", None)
    maps, _ = alm2maps(alms, nside=nside, lmax=lmax, **kw)
    return maps
