"""NILC and HILC on one small synthetic set: GMaster GPU versus the ducc0 CPU path.

Both runs call the existing ``wavelet_ILC`` and ``harmonic_ILC`` functions.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import healpy as hp
import yaml

from pyilc.input import ILCInfo
from pyilc.sht import available_sht
from pyilc.wavelets import Wavelets, harmonic_ILC, wavelet_ILC

_PARAM = "/scratch/scratch-lxu/agent_dev/auto_research_agent/pyilc/input/fg_SEDs_default_params.yml"
_NSIDE = 32
_ELLMAX = 64


def _rel_rms(got, ref) -> float:
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    den = np.sqrt(np.mean(ref ** 2))
    assert den > 0.0
    return float(np.sqrt(np.mean((got - ref) ** 2)) / den)


def _write_maps(directory: Path) -> list[str]:
    # synfast draws from the global numpy RNG. Reseed on every call so the
    # GPU run and the CPU run start from the same sky.
    np.random.seed(4)
    rng = np.random.default_rng(4)
    cls = np.zeros(_ELLMAX + 1)
    cls[2:] = 1.0
    cmb = hp.synfast(cls, _NSIDE, lmax=_ELLMAX - 8, new=True)
    paths = []
    for i in range(2):
        path = directory / f"freq{i}.fits"
        hp.write_map(
            path,
            cmb + 0.05 * rng.standard_normal(cmb.size),
            dtype=np.float64,
            overwrite=True,
        )
        paths.append(str(path))
    return paths


def _yaml(directory: Path, maps: list[str], backend: str, kind: str) -> Path:
    common = {
        "output_dir": str(directory) + "/",
        "output_prefix": "",
        "output_suffix": "",
        "save_weights": "no",
        "save_as": "fits",
        "work_in_healpix": "true",
        "ELLMAX": _ELLMAX,
        "taper_width": 0,
        "N_freqs": 2,
        "bandpass_type": "DeltaBandpasses",
        "freqs_delta_ghz": [143.0, 217.0],
        "freq_map_files": maps,
        "beam_type": "Gaussians",
        "beam_FWHM_arcmin": [30.0, 10.0],
        "N_side": _NSIDE,
        "ILC_preserved_comp": "CMB",
        "N_deproj": 0,
        "ILC_deproj_comps": [],
        "cross_ILC": "false",
        "use_numba": "false",
        "ilc_backend": "numpy",
        "sht_backend": backend,
        "sht_niter": 3,
        "resp_tol": 0.01,
        "param_dict_file": _PARAM,
        "input_units": "K_CMB",
        "print_timing": "false",
        "N_maps_xcorr": 0,
    }
    if kind == "nilc":
        common.update({
            "wavelet_type": "GaussianNeedlets",
            "N_scales": 2,
            "GN_FWHM_arcmin": [120.0],
            "FWHM_pix": [0.3, 0.3],
        })
    else:
        common.update({
            "wavelet_type": "TopHatHarmonic",
            "BinSize": 32,
        })
    path = directory / "input.yml"
    path.write_text(yaml.safe_dump(common))
    return path


def _run(root: Path, backend: str, kind: str) -> np.ndarray:
    work = root / f"{kind}_{backend}"
    work.mkdir()
    maps = _write_maps(work)
    info = ILCInfo(str(_yaml(work, maps, backend, kind)))
    info.read_bandpasses()
    info.read_beams()
    info.read_maps()
    wv = Wavelets(
        N_scales=info.N_scales,
        ELLMAX=info.ELLMAX,
        tol=1.0e-6,
        taper_width=info.taper_width,
    )
    if kind == "nilc":
        wv.GaussianNeedlets(FWHM_arcmin=info.GN_FWHM_arcmin)
        out = wavelet_ILC(wv, info, resp_tol=info.resp_tol, map_images=False, return_ILC_map=True)
        return np.asarray(out, dtype=np.float64)
    wv.TopHatHarmonic(info.ellbins)
    info.maps2alms()
    info.alms2cls()
    harmonic_ILC(wv, info, resp_tol=info.resp_tol, map_images=False)
    written = work / "needletILCmap_component_CMB.fits"
    assert written.is_file(), f"HILC did not write {written}"
    return np.asarray(hp.read_map(written), dtype=np.float64)


def test_nilc_and_hilc_gpu_matches_cpu(tmp_path):
    info = available_sht()
    assert info["gmaster"] and info["ducc0"]
    root = Path(tmp_path)
    for kind in ("nilc", "hilc"):
        cpu = _run(root, "ducc0", kind)
        gpu = _run(root, "gmaster", kind)
        rms = _rel_rms(gpu, cpu)
        print(f"{kind} gpu-vs-cpu rel_rms={rms:.3e}", flush=True)
        assert cpu.shape == gpu.shape == (12 * _NSIDE * _NSIDE,)
        assert np.isfinite(gpu).all()
        assert rms <= 1e-3, f"{kind} rel_rms={rms:.3e}"
