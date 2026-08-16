"""Data loading utilities: open CHIRPS subset, CRU TS 4.08, OISST and NCEP
files, harmonize grids onto the study domain.

Windowed / lazy reads via xarray keep memory low for large NetCDF.
"""
import os
import numpy as np
import xarray as xr
from .wac_config import RAW, LON_MIN, LON_MAX, LAT_MIN, LAT_MAX


def open_chirps():
    """CHIRPS v2.0 global monthly 0.05, 2000-2025, West Africa subset
    (already extracted by src/download_chirps_slice.py)."""
    path = os.path.join(RAW, "chirps_westafrica_monthly.nc")
    ds = xr.open_dataset(path, chunks={"time": 12})
    lon_name = "lat" if "lat" in ds.coords else None
    return ds


def clean_grid(ds, lat_name="lat", lon_name="lon"):
    """Ensure 0-360 or -180-180 longitudes are consistent, and sort."""
    lon = ds[lon_name].values
    if (lon > 180).any():
        ds = ds.assign_coords({lon_name: np.where(lon > 180, lon - 360, lon)})
    ds = ds.sortby(lat_name).sortby(lon_name)
    return ds


def load_cru(variable="pre", years=(2000, 2025)):
    """Load CRU TS 4.08 (.dat.nc.gz -> open directly, xarray supports it).

    CRU grid: lat 89.75..-89.75 by -0.5 (ascending order: 89.75 first).
    Returns monthly series for the study area.
    """
    path = os.path.join(RAW, f"cru_ts4.08.1901.2023.{variable}.dat.nc.gz")
    ds = xr.open_dataset(path, chunks={"time": 240})
    ds = ds.sel(lon=slice(LON_MIN, LON_MAX), lat=slice(LAT_MIN, LAT_MAX))
    # restrict to period
    ds = ds.sel(time=slice(f"{years[0]}-01-01", f"{years[1]}-12-31"))
    return ds


def load_oisst_monthly():
    """NOAA OISST v2.1 high-res monthly mean from PSL."""
    path = os.path.join(RAW, "oisst_monmean.nc")
    if not os.path.exists(path):
        path = "/tmp/oisst_monmean.nc"
    ds = xr.open_dataset(path, chunks={"time": 48})
    ds = clean_grid(ds)
    ds = ds.sel(lon=slice(LON_MIN, LON_MAX), lat=slice(LAT_MIN, LAT_MAX))
    return ds


def load_ncep(var):
    """Load NCEP Reanalysis I monthly means (uwnd, vwnd, slp) from /tmp."""
    files = {
        "uwnd": "/tmp/ncep_u850_2000_2024.nc",
        "vwnd": "/tmp/ncep_vwnd_2000_2024.nc",
        "slp": "/tmp/ncep_slp_2000_2024.nc",
    }
    ds = xr.open_dataset(files[var], chunks={"time": 60})
    ds = clean_grid(ds)
    ds = ds.sel(lon=slice(LON_MIN, LON_MAX), lat=slice(LAT_MIN, LAT_MAX))
    ds = ds.sel(time=slice("2000-01-01", "2024-12-31"))
    return ds


def point_series(ds, var_name, lon, lat, lat_name="lat", lon_name="lon"):
    """Nearest-gridpoint time series."""
    sel = {lon_name: lon, lat_name: lat}
    sel = {k: v for k, v in sel.items() if k in ds.dims}
    s = ds[var_name].sel(sel, method="nearest")
    return s
