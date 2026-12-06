"""pyilc. JAX x64 is enabled here, before any submodule imports jax.

The GPU spherical-harmonic path (GMaster's difference-form march) misses a
relative rms of 1e-4 against healpy above nside ~128 when JAX runs in float32.
"""
import os

os.environ["JAX_ENABLE_X64"] = "1"
# Fuse each Jacobi loop into one GPU program. The default cap (768) leaves
# nside >= 512 as a chain of eager dispatches, so the GPU is idle most of the
# wall time. 8192 covers every nside-2048 band limit and nside 4096 up to
# lmax = 8191. A lower value in the environment is left alone.
os.environ.setdefault("GMASTER_MARCH_TRACED_MAX_L", "8192")
