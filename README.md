# Per‑Observation RFI FOM Pipeline

This repository computes a scalar **Figure of Merit (FOM)** per observation from an RFI probability cube (time × frequency × antenna). It supports Zarr stores, xarray+Dask, known‑band masking, a user **clean region**, and a traffic‑light policy with multipliers.

## Quickstart
```bash
python -m pip install xarray dask[complete] numpy pandas pyyaml
python examples/run_fom_example.py /path/to/obs.zarr known_rfi_catalog.csv configs/fom_config.yml
```

## Inputs
- Zarr Dataset with variable `P_RFI` and dims `(time, freqs, ants)`
- CSV of known RFI bands with `f_lo_hz,f_hi_hz[,label]`
- YAML config to specify clean region, weights, and policy

## Outputs
- Scalar FOM printed to stdout
- Intermediate features in‑memory (attach `weighted_P`, `w_f`, `w_t`, `M_f` in Dataset)

## Next
- Wire in your existing loaders and band catalogs
- Extend `report.py` and `stress_test.py`
- Add callable registries for custom weights and policies
