import argparse
import logging
from pathlib import Path

import pandas as pd
import xarray as xr

from fomlib import (
    load_observation_zarr,
    make_known_rfi_mask,
    build_clean_region_mask,
    apply_masks,
    compute_basic_metrics,
    compute_band_occupancy,
    compute_fom_scalar,
    load_policy_from_config,
)


def main():
    parser = argparse.ArgumentParser(description="Compute per‑observation RFI FOM")
    parser.add_argument("zarr", type=str, help="Path to observation .zarr store")
    parser.add_argument("known_rfi_csv", type=str, help="CSV with columns f_lo_hz,f_hi_hz,label (optional)")
    parser.add_argument("config_yaml", type=str, help="YAML config file")
    parser.add_argument("--prob-var", default="P_RFI", help="Probability variable name")
    parser.add_argument("--thresh", type=float, default=0.5, help="Occupancy threshold")
    parser.add_argument("--log", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log.upper()))

    # Load inputs
    ds = load_observation_zarr(args.zarr, prob_var=args.prob_var)
    known = pd.read_csv(args.known_rfi_csv)

    # Build masks
    known_mask = make_known_rfi_mask(ds.freqs, known)

    # Load config
    import yaml
    cfg = yaml.safe_load(Path(args.config_yaml).read_text())

    # User clean region from config (Hz)
    clean_bands = cfg.get("clean_region_bands_hz", None)
    clean_mask = build_clean_region_mask(ds.freqs, clean_bands)

    # Apply masks
    ds = apply_masks(ds, prob_var=args.prob_var, known_rfi_mask=known_mask, clean_region_mask=clean_mask)

    # Features used for policy classification
    feats = compute_basic_metrics(ds, prob_var=args.prob_var)
    occ = compute_band_occupancy(ds, prob_var=args.prob_var, thresh=args.thresh)
    feats = feats.assign(occupancy=occ)

    # Merge features into ds for policy logic
    ds = xr.merge([ds, feats])

    # Build weights and multipliers from config
    w_f, w_t, M_f = load_policy_from_config(ds, cfg)

    # FOM
    fom_val = compute_fom_scalar(ds, prob_var=args.prob_var, w_f=w_f, w_t=w_t, M_f=M_f)

    print(f"FOM (scalar) = {fom_val:.6f}")


if __name__ == "__main__":
    main()
