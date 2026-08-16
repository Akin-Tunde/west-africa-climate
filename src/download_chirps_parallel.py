"""Parallel CHIRPS monthly downloader.
Faster than the sequential script: starts up to N wget downloads at once
(one per year), each targeting the West Africa lon/lat subset via an
HTTP range-style trick is NOT possible (netcdf classic format is NOT
range-readable for non-leader records), so instead each year's global
file is downloaded in parallel, then subsetted with xarray as soon as
that year's download completes.

To avoid double work with the sequential runner, this script only processes
years that do not yet have a *_sub.nc file in RAW/chirps_parts/.
"""
import os
import sys
import time
import subprocess
import threading
import numpy as np
import xarray as xr

BASE = ("https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_monthly"
        "/netcdf/byYear/chirps-v2.0.{year}.monthly.nc")
RAW = "/home/ubuntu/west-africa-climate/data/raw/chirps_parts"
OUT = "/home/ubuntu/west-africa-climate/data/raw/chirps_westafrica_monthly.nc"
LON_MIN, LON_MAX = -20.0, 20.0
LAT_MIN, LAT_MAX = 0.0, 22.0
N_WORKERS = 4
YEARS = list(range(2000, 2026))

lock = threading.Lock()
done = []


def dl_year(y):
    src = f"{RAW}/chirps_{y}.nc"
    sub = f"{RAW}/chirps_{y}_sub.nc"
    with lock:
        if os.path.exists(sub):
            return f"[{y}] already have subset"
    t0 = time.time()
    for attempt in range(6):
        r = subprocess.run(
            ["wget", "-c", "-q", "--timeout=120", "--tries=2",
             "-O", src, BASE.format(year=y)],
            capture_output=True)
        if r.returncode == 0 and os.path.exists(src) and os.path.getsize(src) > 1e6:
            try:
                ds = xr.open_dataset(src)
                lat_name = "lat" if "lat" in ds.coords else "latitude"
                lon_name = "lon" if "lon" in ds.coords else "longitude"
                subds = ds.sel({lat_name: slice(LAT_MIN, LAT_MAX),
                                lon_name: slice(LON_MIN, LON_MAX)})
                subds = subds.rename({lat_name: "lat", lon_name: "lon"})
                subds.to_netcdf(sub)
                os.remove(src)
                with lock:
                    print(f"[{y}] subset ready ({time.time()-t0:.0f}s)", flush=True)
                    done.append(y)
                return
            except Exception as e:
                print(f"[{y}] subset error: {e}; keeping src for resume", flush=True)
        print(f"[{y}] retry {attempt+1} (rc={r.returncode})", flush=True)
        time.sleep(3)
    print(f"[{y}] FAILED after 6 attempts", flush=True)


if __name__ == "__main__":
    missing = [y for y in YEARS
               if not os.path.exists(f"{RAW}/chirps_{y}_sub.nc")]
    print(f"{len(missing)} years still needed: {missing}", flush=True)
    if len(missing) == YEARS.__len__() or True:
        # stop the sequential runner? No — kill it by leaving it; it will
        # skip years that already have subsets (it re-checks os.path.exists)
        # and then fail at merge if parts missing... The sequential runner
        # requires ALL years to exist before merging. To avoid conflict we
        # simply exit the sequential runner first:
        os.system("pkill -f 'python3 -u src/download_chirps_slice.py'")
        time.sleep(1)
    threads = []
    sem = threading.Semaphore(N_WORKERS)

    def run(y):
        sem.acquire()
        try:
            dl_year(y)
        finally:
            sem.release()

    for y in missing:
        t = threading.Thread(target=run, args=(y,), daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    have = [y for y in YEARS if os.path.exists(f"{RAW}/chirps_{y}_sub.nc")]
    print(f"\nhave {len(have)}/26 subsets", flush=True)
    if len(have) == len(YEARS):
        print("merging...", flush=True)
        ds = xr.concat([xr.open_dataset(f"{RAW}/chirps_{y}_sub.nc")
                        for y in YEARS], dim="time")
        ds.to_netcdf(OUT)
        for y in YEARS:
            p = f"{RAW}/chirps_{y}_sub.nc"
            if os.path.exists(p):
                os.remove(p)
        print(f"done: {OUT}", {k: tuple(v.shape) for k, v in ds.variables.items()
                              if hasattr(v, "shape")}, flush=True)
    else:
        print(f"missing {set(YEARS) - set(have)}; rerun later", flush=True)
