"""ctypes bindings for the Rust engine in src/lib.rs, compiled with cargo on first use."""
import ctypes
import logging
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCES = [ROOT / "src" / "lib.rs", ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
LIBRARY = ROOT / "target" / "release" / {
    "win32": "mc_engine.dll", "darwin": "libmc_engine.dylib"
}.get(sys.platform, "libmc_engine.so")


@lru_cache(maxsize=1)
def load() -> Optional[ctypes.CDLL]:
    """Return the compiled engine, or None when it cannot be built."""
    try:
        if not LIBRARY.exists() or LIBRARY.stat().st_mtime < max(f.stat().st_mtime for f in SOURCES):
            logging.info("Building the Rust engine (first run only)")
            subprocess.run(["cargo", "build", "--release", "--locked"], cwd=ROOT,
                           check=True, capture_output=True, text=True)
        library = ctypes.CDLL(str(LIBRARY))
    except (OSError, subprocess.CalledProcessError) as exc:
        logging.warning("Rust engine unavailable, using NumPy: %s", getattr(exc, "stderr", None) or exc)
        return None
    real, size, pointer = ctypes.c_double, ctypes.c_size_t, ctypes.c_void_p
    library.simulate_jumps.argtypes = [real] * 7 + [size, size, ctypes.c_uint64, pointer]
    library.simulate_heston.argtypes = [real] * 8 + [size, size, ctypes.c_uint64, pointer]
    library.path_bands.argtypes = [pointer, size, size, pointer]
    for function in (library.simulate_jumps, library.simulate_heston, library.path_bands):
        function.restype = None
    return library


def simulate_jumps(s0: float, mu: float, sigma: float, years: float, n_paths: int,
                   trading_days: int = 252, seed: int = 42, lambda_jumps: float = 0.0,
                   mu_jump: float = 0.0, sigma_jump: float = 0.0) -> np.ndarray:
    """Merton jump diffusion; the default of no jumps is plain GBM."""
    steps = max(1, round(years * trading_days))
    paths = np.empty((n_paths, steps + 1))
    load().simulate_jumps(s0, mu, sigma, lambda_jumps, mu_jump, sigma_jump,
                          1.0 / trading_days, n_paths, steps, seed, paths.ctypes.data)
    return paths


def simulate_heston(s0: float, v0: float, kappa: float, theta: float, sigma_v: float,
                    rho: float, mu: float, years: float, n_paths: int,
                    trading_days: int = 252, seed: int = 42) -> np.ndarray:
    steps = max(1, round(years * trading_days))
    paths = np.empty((n_paths, steps + 1))
    load().simulate_heston(s0, mu, v0, kappa, theta, sigma_v, rho,
                           1.0 / trading_days, n_paths, steps, seed, paths.ctypes.data)
    return paths


def path_bands(paths: np.ndarray) -> np.ndarray:
    """Rows: mean, 5th, 50th and 95th percentile of the paths at each step."""
    if load() is None:
        return np.vstack([paths.mean(axis=0), np.percentile(paths, [5, 50, 95], axis=0)])
    paths = np.ascontiguousarray(paths, dtype=np.float64)  # JAX returns float32
    bands = np.empty((paths.shape[1], 4))
    load().path_bands(paths.ctypes.data, *paths.shape, bands.ctypes.data)
    return bands.T
