#!/usr/bin/env python
"""CPU SHT microbench: healpy (libsharp) vs ducc0 for HILC-sized transforms."""
from __future__ import annotations

import json
import time
from pathlib import Path

import healpy as hp
import numpy as np

from pyilc.sht import alm2map, map2alm

CONFIGS = [
    {"label": "nside256_lmax512", "nside": 256, "lmax": 512},
    {"label": "nside512_lmax1024", "nside": 512, "lmax": 1024},
    {"label": "nside1024_lmax2048", "nside": 1024, "lmax": 2048},
]


def _tmin(fn, n=2):
    fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def main():
    rng = np.random.default_rng(0)
    rows = []
    print(f"{'config':<22} {'op':<10} {'healpy_s':>10} {'ducc0_s':>10} {'speedup':>8}")
    print("-" * 64)
    for cfg in CONFIGS:
        nside, lmax = cfg["nside"], cfg["lmax"]
        m = rng.standard_normal(12 * nside**2).astype(np.float64)
        hp_a = _tmin(lambda: hp.map2alm(m, lmax=lmax, iter=3), n=1 if nside >= 1024 else 2)
        d0 = _tmin(lambda: map2alm(m, lmax=lmax, niter=0, backend="ducc0"), n=1 if nside >= 1024 else 2)
        d3 = _tmin(lambda: map2alm(m, lmax=lmax, niter=3, backend="ducc0"), n=1 if nside >= 1024 else 2)
        alm = hp.map2alm(m, lmax=lmax, iter=0)
        hp_s = _tmin(lambda: hp.alm2map(alm, nside=nside, lmax=lmax), n=1 if nside >= 1024 else 2)
        ds = _tmin(lambda: alm2map(alm, nside=nside, lmax=lmax, backend="ducc0"), n=1 if nside >= 1024 else 2)
        print(f"{cfg['label']:<22} {'map2alm3':<10} {hp_a:10.4f} {d3:10.4f} {hp_a/d3:8.1f}")
        print(f"{cfg['label']:<22} {'map2alm0':<10} {hp_a:10.4f} {d0:10.4f} {hp_a/d0:8.1f}")
        print(f"{cfg['label']:<22} {'alm2map':<10} {hp_s:10.4f} {ds:10.4f} {hp_s/ds:8.1f}")
        rows.append(
            {
                **cfg,
                "healpy_map2alm_iter3_s": hp_a,
                "ducc0_map2alm_iter3_s": d3,
                "ducc0_map2alm_iter0_s": d0,
                "healpy_alm2map_s": hp_s,
                "ducc0_alm2map_s": ds,
            }
        )
    out = Path(__file__).resolve().parent / "results" / "sht_bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"configs": rows}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
