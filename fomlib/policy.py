from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, Optional
import numpy as np
import xarray as xr
import yaml


@dataclass
class FrequencyWeight:
    """Frequency weight function w_f(f).

    Provide either array_like values aligned to freqs or a callable(freqs_hz)->weights.
    """
    values: Optional[np.ndarray] = None
    fn: Optional[Callable[[np.ndarray], np.ndarray]] = None

    def __call__(self, freqs_hz: np.ndarray) -> np.ndarray:
        if self.fn is not None:
            w = np.asarray(self.fn(freqs_hz), dtype=float)
        elif self.values is not None:
            if self.values.shape != freqs_hz.shape:
                raise ValueError("FrequencyWeight.values must match freqs shape")
            w = np.asarray(self.values, dtype=float)
        else:
            w = np.ones_like(freqs_hz, dtype=float)
        return w


@dataclass
class TimeWeight:
    """Time weight function w_t(t). Provide array_like aligned to time or a callable."""
    values: Optional[np.ndarray] = None
    fn: Optional[Callable[[np.ndarray], np.ndarray]] = None

    def __call__(self, time_vals: np.ndarray) -> np.ndarray:
        if self.fn is not None:
            w = np.asarray(self.fn(time_vals), dtype=float)
        elif self.values is not None:
            if self.values.shape != time_vals.shape:
                raise ValueError("TimeWeight.values must match time shape")
            w = np.asarray(self.values, dtype=float)
        else:
            w = np.ones_like(time_vals, dtype=float)
        return w


@dataclass
class PolicyMultiplier:
    """Policy multiplier M(f): piecewise multipliers by frequency masks (e.g., traffic‑light)."""
    green_mult: float = 1.0
    amber_mult: float = 1.25
    red_mult: float = 1.75

    # Expect boolean arrays over freqs identifying categories
    def __call__(self, *, green: np.ndarray, amber: np.ndarray, red: np.ndarray) -> np.ndarray:
        if not (green.shape == amber.shape == red.shape):
            raise ValueError("green/amber/red masks must have same shape")
        M = np.ones_like(green, dtype=float)
        M = np.where(green, self.green_mult, M)
        M = np.where(amber, self.amber_mult, M)
        M = np.where(red,   self.red_mult,   M)
        return M


def load_policy_from_config(
    ds: xr.Dataset,
    cfg: Dict,
) -> tuple[FrequencyWeight, TimeWeight, np.ndarray]:
    """Construct weight functions and per‑freq multipliers from YAML config.

    Returns
    -------
    (w_f, w_t, M_f) where:
      - w_f: FrequencyWeight
      - w_t: TimeWeight
      - M_f: array of multipliers per frequency (aligned to ds.freqs)
    """
    freqs = ds["freqs"].to_numpy()

    # Frequency weights (default 1)
    wf_cfg = cfg.get("frequency_weight", {})
    if "flat" in wf_cfg:
        w_f = FrequencyWeight(values=np.full_like(freqs, float(wf_cfg["flat"])) )
    elif "callable" in wf_cfg:
        # Placeholder: user can plug in callable registry later
        raise NotImplementedError("Callable frequency weights require registry wiring.")
    else:
        # penalize known bands slightly if requested
        if bool(cfg.get("downweight_known_bands", False)) and "known_rfi_mask" in ds.coords:
            w = np.where(ds["known_rfi_mask"].to_numpy(), float(cfg.get("known_band_weight", 0.8)), 1.0)
            w_f = FrequencyWeight(values=w)
        else:
            w_f = FrequencyWeight()

    # Time weights (default 1)
    wt_cfg = cfg.get("time_weight", {})
    if "flat" in wt_cfg:
        # shape will be broadcast later; keep scalar here
        w_t = TimeWeight(fn=lambda tvals, c=float(wt_cfg["flat"]): np.full_like(tvals, c, dtype=float))
    else:
        w_t = TimeWeight()

    # Policy multipliers by traffic light
    pm_cfg = cfg.get("policy_multipliers", {"green":1.0, "amber":1.25, "red":1.75})
    pm = PolicyMultiplier(
        green_mult=float(pm_cfg.get("green", 1.0)),
        amber_mult=float(pm_cfg.get("amber", 1.25)),
        red_mult=float(pm_cfg.get("red", 1.75)),
    )

    # Build masks per cfg thresholds using occupancy if available, else P_mean_freq
    if "traffic_light" in cfg:
        tl = cfg["traffic_light"]
        # Use a metric to classify per‑freq risk (occupancy > thr)
        if "occupancy" in ds:
            metric = ds["occupancy"].to_numpy()
        elif "P_mean_freq" in ds:
            metric = ds["P_mean_freq"].to_numpy()
        else:
            raise ValueError("Dataset must contain 'occupancy' or 'P_mean_freq' to classify traffic light.")

        green_mask = metric < float(tl.get("green_lt", 0.2))
        red_mask   = metric >= float(tl.get("red_gte", 0.6))
        amber_mask = (~green_mask) & (~red_mask)
        M_f = pm(green=green_mask, amber=amber_mask, red=red_mask)
    else:
        M_f = np.ones_like(freqs, dtype=float)

    return w_f, w_t, M_f
