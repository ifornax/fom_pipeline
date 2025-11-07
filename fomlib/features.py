from __future__ import annotations
from typing import Dict, Optional
import numpy as np
import xarray as xr


def compute_basic_metrics(
    ds: xr.Dataset,
    *,
    prob_var: str = "P_RFI",
) -> xr.Dataset:
    """Compute simple descriptive metrics over time/ants per frequency.

    Returns a Dataset with:
    - P_mean_freq: mean P_RFI over time×ants, per freq
    - P_q90_freq:  90th percentile P_RFI over time×ants, per freq
    - P_peak_time: time index of maximum mean over freqs×ants (diagnostic)
    """
    P = ds[prob_var]
    # Reduce over time×ants for per‑freq summaries
    P_mean_freq = P.mean(dim=("time", "ants"))
    P_q90_freq = P.quantile(0.90, dim=("time", "ants"))

    # Diagnostic: when is activity worst? (mean over freqs×ants per time)
    P_time = P.mean(dim=("freqs", "ants"))
    peak_time_idx = P_time.argmax(dim="time")
    P_peak_time = P_time.time.isel(time=peak_time_idx)

    out = xr.Dataset({
        "P_mean_freq": P_mean_freq,
        "P_q90_freq": P_q90_freq,
        "P_peak_time": P_peak_time,
    })
    return out


def compute_band_occupancy(
    ds: xr.Dataset,
    *,
    prob_var: str = "P_RFI",
    thresh: float = 0.5,
    reduce_over: tuple = ("time", "ants"),
) -> xr.DataArray:
    """Compute occupancy fraction per frequency as P(P_RFI > thresh).

    Returns a DataArray with dims (freqs,) giving fraction in [0,1].
    """
    P = ds[prob_var]
    occ = (P > thresh).mean(dim=reduce_over)
    occ.name = f"occupancy_gt_{thresh:.2f}"
    occ.attrs["description"] = "Fraction of time×ants with probability above threshold"
    return occ
