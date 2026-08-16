"""Download West Africa slices of CHIRPS global monthly NetCDFs (per-year files).

Each per-year file (~170 MB) uses classic NetCDF with global records, so the
whole file must be streamed to read any time slice. We download with wget -c
(retry/resume), then extract the latitude/longitude subset (20W-20E, 0-22N)
with xarray, and concatenate all years into a single NetCDF.
"""
import os
import sys
import subprocess
import time
import numpy as np
import xarray as xr

BASE = ("https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_monthly"
        "/netcdf/byYear/chirps-v2.0.{year}.monthly.nc")
RAW = "/home/ubuntu/west-africa-climate/data/raw/chirps_parts"
OUT = "/home/ubuntu/west-africa-climate/data/raw/chirps_westafrica_monthly.nc"
LON_MIN, LON_MAX = -20.0, 20.0
LAT_MIN, LAT_MAX = 0.0, 22.0


def dl(url, path):
    for attempt in range(6):
        r = subprocess.run(
            ["wget", "-c", "-q", "--timeout=120", "--tries=2", "-O", path, url],
            capture_output=True)
        if r.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 1e6:
            return True
        print(f"  retry {attempt+1} (rc={r.returncode})")
        time.sleep(3)
    return False


if __name__ == "__main__":
    y0, y1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (2000, 2025)
    years = list(range(y0, y1 + 1))
    t0 = time.time()
    for y in years:
        src = f"{RAW}/chirps_{y}.nc"
        sub = f"{RAW}/chirps_{y}_sub.nc"
        if not os.path.exists(sub):
            if not os.path.exists(src):
                print(f"[{y}] downloading...", flush=True)
                if not dl(BASE.format(year=y), src):
                    raise SystemExit(f"failed to download {y}")
            print(f"[{y}] {os.path.getsize(src)/1e6:.0f} MB, extracting subset...", flush=True)
            ds = xr.open_dataset(src)
            lat_name = "lat" if "lat" in ds.coords else "latitude"
            lon_name = "lon" if "lon" in ds.coords else "longitude"
            subds = ds.sel({lat_name: slice(LAT_MIN, LAT_MAX),
                            lon_name: slice(LON_MIN, LON_MAX)})
            subds = subds.rename({lat_name: "lat", lon_name: "lon"})
            subds.to_netcdf(sub)
            os.remove(src)
        print(f"[{y}] subset ready ({time.time()-t0:.0f}s)", flush=True)
    print("merging...", flush=True)
    ds = xr.concat([xr.open_dataset(f"{RAW}/chirps_{y}_sub.nc") for y in years], dim="time")
    ds.to_netcdf(OUT)
    for y in years:
        p = f"{RAW}/chirps_{y}_sub.nc"
        if os.path.exists(p):
            os.remove(p)
    print(f"done: {OUT}", {k: tuple(v.shape) for k, v in ds.variables.items()
                          if hasattr(v, "shape")}, f"({time.time()-t0:.0f}s)")
