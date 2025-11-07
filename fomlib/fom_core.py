from __future__ import annotations
from typing import Optional
import numpy as np
import xarray as xr

from .policy import FrequencyWeight, TimeWeight


def compute_fom_scalar(
    ds: xr.Dataset,
    *,
    prob_var: str = "P_RFI",
    w_f: Optional[FrequencyWeight] = None,
    w_t: Optional[TimeWeight] = None,
    M_f: Optional[np.ndarray] = None,
) -> float:
    """Compute the scalar per‑observation FOM.

    Formula (Case B):
        FOM = (1 / (N_t N_f N_a)) * sum_{t,f,a} [ P_RFI(t,f,a) * w_f(f) * w_t(t) * M(f) ]

    Notes
    -----
    - Frequencies should already be restricted to the *clean region* in preprocessing.
    - Known RFI bands are represented via weights (w_f) or multipliers (M_f).
    """
    P = ds[prob_var]
    time_vals = ds["time"].to_numpy()
    freq_vals = ds["freqs"].to_numpy()

    # Defaults: all ones
    wf = (w_f or FrequencyWeight())(freq_vals)  # shape (F,)
    wt = (w_t or TimeWeight())(time_vals)       # shape (T,)
    Mf = M_f if M_f is not None else np.ones_like(freq_vals, dtype=float)

    # Broadcast to P dims: (time, freqs, ants)
    WF = xr.DataArray(wf, dims=("freqs",), coords={"freqs": ds.freqs})
    WT = xr.DataArray(wt, dims=("time",), coords={"time": ds.time})
    MF = xr.DataArray(Mf, dims=("freqs",), coords={"freqs": ds.freqs})

    weighted = P * WF * WT * MF
    fom = weighted.mean().item()

    # attach useful debug products for reporting
    ds["w_f"] = WF
    ds["w_t"] = WT
    ds["M_f"] = MF
    ds["weighted_P"] = weighted

    return float(fom)
