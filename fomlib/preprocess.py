from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger(__name__)

# -----------------------------
# Data loading & masking
# -----------------------------

def load_observation_zarr(
    zarr_path: str,
    *,
    prob_var: str = "P_RFI",  # name of probability variable in the Dataset
    chunks: "auto" | dict | None = "auto",
    consolidated: bool = True,
    engine: Optional[str] = None,
) -> xr.Dataset:
    """Load a single observation stored as a Zarr dataset.

    Parameters
    ----------
    zarr_path : str
        Path to the Zarr store (directory).
    prob_var : str
        Name of the probability variable (e.g., "P_RFI"). Must have dims (time, freqs, ants).
    chunks : "auto" | dict | None
        Dask chunking; "auto" is recommended for large stores.
    consolidated : bool
        Use consolidated metadata if available.
    engine : Optional[str]
        xarray engine override; usually not needed for Zarr.

    Returns
    -------
    xr.Dataset
        Dataset with required coordinates (time, freqs, ants) and the probability variable.
    """
    logger.info("Loading Zarr: %s", zarr_path)
    ds = xr.open_zarr(zarr_path, chunks=chunks, consolidated=consolidated, engine=engine)

    # Basic validation
    if prob_var not in ds:
        raise KeyError(f"Variable '{prob_var}' not found in dataset variables: {list(ds.data_vars)}")
    required_dims = ("time", "freqs", "ants")
    if tuple(ds[prob_var].dims) != required_dims:
        raise ValueError(
            f"'{prob_var}' must have dims {required_dims}, got {tuple(ds[prob_var].dims)}"
        )

    # Ensure freqs are in Hz and a coordinate named 'freqs'
    if "freqs" not in ds.coords:
        raise KeyError("Dataset must contain 'freqs' coordinate")

    # Attach attrs for provenance
    ds[prob_var].attrs.setdefault("long_name", "RFI contamination probability")
    ds[prob_var].attrs.setdefault("units", "1")
    ds.attrs.setdefault("source", zarr_path)

    logger.info("Loaded Dataset: %s", ds)
    return ds


def make_known_rfi_mask(
    freqs_hz: xr.DataArray | np.ndarray,
    known_table: pd.DataFrame,
    *,
    f_lo_col: str = "f_lo_hz",
    f_hi_col: str = "f_hi_hz",
    inclusive: str = "both",
) -> xr.DataArray:
    """Build a boolean mask over frequency marking *known* RFI bands.

    Parameters
    ----------
    freqs_hz : array-like
        Frequency coordinate in Hz.
    known_table : pd.DataFrame
        Table with at least [f_lo_col, f_hi_col] columns (Hz). Can include labels.
    f_lo_col, f_hi_col : str
        Column names for low/high band edges in Hz.
    inclusive : {"both", "left", "right", "neither"}
        Inclusivity for band edge comparisons.

    Returns
    -------
    xr.DataArray
        Boolean array of shape (freqs,) with True where frequency is in a known RFI band.
    """
    freqs = xr.DataArray(np.asarray(freqs_hz), dims=("freqs",), coords={"freqs": freqs_hz})
    mask = xr.zeros_like(freqs, dtype=bool)

    if known_table.empty:
        return mask

    # Vectorized band mask construction
    side = {
        "both": (True, True),
        "left": (True, False),
        "right": (False, True),
        "neither": (False, False),
    }[inclusive]

    for _, row in known_table.iterrows():
        lo = float(row[f_lo_col])
        hi = float(row[f_hi_col])
        if np.isnan(lo) or np.isnan(hi) or hi <= lo:
            logger.warning("Skipping invalid band: lo=%s hi=%s", lo, hi)
            continue
        if side[0] and side[1]:
            mask = mask | ((freqs >= lo) & (freqs <= hi))
        elif side[0]:
            mask = mask | ((freqs >= lo) & (freqs < hi))
        elif side[1]:
            mask = mask | ((freqs > lo) & (freqs <= hi))
        else:
            mask = mask | ((freqs > lo) & (freqs < hi))
    mask.name = "known_rfi_mask"
    return mask


def build_clean_region_mask(
    freqs_hz: xr.DataArray | np.ndarray,
    clean_bands_hz: Iterable[Tuple[float, float]] | None,
    *,
    inclusive: str = "both",
) -> xr.DataArray:
    """Build a boolean mask over frequency marking the *user‑defined clean region*.

    If `clean_bands_hz` is None or empty, this returns an all‑True mask (i.e., no extra restriction).
    """
    freqs = xr.DataArray(np.asarray(freqs_hz), dims=("freqs",), coords={"freqs": freqs_hz})
    if not clean_bands_hz:
        return xr.ones_like(freqs, dtype=bool)

    side = {
        "both": (True, True),
        "left": (True, False),
        "right": (False, True),
        "neither": (False, False),
    }[inclusive]

    mask = xr.zeros_like(freqs, dtype=bool)
    for lo, hi in clean_bands_hz:
        lo = float(lo); hi = float(hi)
        if np.isnan(lo) or np.isnan(hi) or hi <= lo:
            logger.warning("Skipping invalid clean band: lo=%s hi=%s", lo, hi)
            continue
        if side[0] and side[1]:
            band = ((freqs >= lo) & (freqs <= hi))
        elif side[0]:
            band = ((freqs >= lo) & (freqs < hi))
        elif side[1]:
            band = ((freqs > lo) & (freqs <= hi))
        else:
            band = ((freqs > lo) & (freqs < hi))
        mask = mask | band
    mask.name = "clean_region_mask"
    return mask


def apply_masks(
    ds: xr.Dataset,
    *,
    prob_var: str = "P_RFI",
    known_rfi_mask: Optional[xr.DataArray] = None,  # dims: (freqs,)
    clean_region_mask: Optional[xr.DataArray] = None,  # dims: (freqs,)
    keep_vars: Optional[Iterable[str]] = None,
) -> xr.Dataset:
    """Apply known‑RFI and clean‑region masks and attach them to the dataset.

    - The *analytical* region for FOM is: freqs where `clean_region_mask` is True.
    - Known RFI bands are not directly masked out here; they are marked and can be
      down‑weighted via policy multipliers/weights in later stages.

    Returns a shallow copy with masks and a reduced frequency selection if `clean_region_mask` is given.
    """
    if prob_var not in ds:
        raise KeyError(f"Variable '{prob_var}' not found")

    out = ds

    # Attach masks as coordinates for downstream convenience
    if known_rfi_mask is not None:
        if known_rfi_mask.dims != ("freqs",):
            raise ValueError("known_rfi_mask must have dims ('freqs',)")
        out = out.assign_coords(known_rfi_mask=known_rfi_mask)

    if clean_region_mask is not None:
        if clean_region_mask.dims != ("freqs",):
            raise ValueError("clean_region_mask must have dims ('freqs',)")
        # Select only clean freqs for subsequent computation
        out = out.sel(freqs=out.freqs.where(clean_region_mask, drop=True))
        out = out.assign_coords(clean_region_mask=clean_region_mask.sel(freqs=out.freqs))

    # Optionally drop extra variables
    if keep_vars is not None:
        drop_vars = [v for v in out.data_vars if v not in set(keep_vars) | {prob_var}]
        out = out.drop_vars(drop_vars)

    # Keep provenance
    out.attrs.update({
        "masking.note": "Dataset frequencies limited to clean_region_mask if provided.",
        "prob_var": prob_var,
    })
    return out
