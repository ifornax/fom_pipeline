import numpy as np
import xarray as xr
from fomlib.fom_core import compute_fom_scalar
from fomlib.policy import FrequencyWeight, TimeWeight


def test_compute_fom_scalar_identity():
    T, F, A = 4, 3, 2
    P = xr.DataArray(np.full((T, F, A), 0.5), dims=("time", "freqs", "ants"))
    ds = xr.Dataset({"P_RFI": P}, coords={"time": np.arange(T), "freqs": np.arange(F), "ants": np.arange(A)})
    assert np.isclose(compute_fom_scalar(ds), 0.5)


def test_compute_fom_scalar_weights():
    T, F, A = 2, 2, 1
    P = xr.DataArray(np.array([[[0.2],[0.8]], [[0.2],[0.8]]]), dims=("time","freqs","ants"))
    ds = xr.Dataset({"P_RFI": P}, coords={"time": np.arange(T), "freqs": np.array([100,200]), "ants": [0]})
    w_f = FrequencyWeight(values=np.array([1.0, 2.0]))
    w_t = TimeWeight(fn=lambda t: np.array([1.0, 1.0]))
    fom = compute_fom_scalar(ds, w_f=w_f, w_t=w_t)
    # mean over all = average of [0.2*1, 0.8*2] replicated over time = (0.2 + 1.6)/2 = 0.9
    assert np.isclose(fom, 0.9)
