# === path: fomlib/__init__.py ===
"""fomlib: Core library for per‑observation RFI Figure of Merit (FOM).

Modules
-------
- preprocess: Loading, masking (known RFI + user clean region), normalization
- features:   Feature derivation from probability cubes (time × freq × ants)
- fom_core:   Scalar FOM computation with policy multipliers
- policy:     Traffic‑light policy and weighting functions
- report:     Summaries (stub for now; wire up later)
- stress_test: Sensitivity and robustness tests (stub for now)

All functions are designed for xarray + Dask for scalable I/O and compute.
"""
from .preprocess import (
    load_observation_zarr,
    make_known_rfi_mask,
    build_clean_region_mask,
    apply_masks,
)
from .features import (
    compute_basic_metrics,
    compute_band_occupancy,
)
from .fom_core import compute_fom_scalar
from .policy import (
    FrequencyWeight,
    TimeWeight,
    PolicyMultiplier,
    load_policy_from_config,
)

__all__ = [
    "load_observation_zarr",
    "make_known_rfi_mask",
    "build_clean_region_mask",
    "apply_masks",
    "compute_basic_metrics",
    "compute_band_occupancy",
    "compute_fom_scalar",
    "FrequencyWeight",
    "TimeWeight",
    "PolicyMultiplier",
    "load_policy_from_config",
]
