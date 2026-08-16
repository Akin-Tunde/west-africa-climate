"""Fetch NOAA OISST v2.1 daily SST for the West Africa ocean region via the
NCEI ERDDAP OPeNDAP service (no registration, free).

Dataset: ncdc_oisst_v2_avhrr_by_time_zlev_lat_lon
Variables: sst (analysed SST), ice, err, anom — all dims [time][depth][lat][lon].
Region: 20W-20E, 0-22N. Years: 2000-2025 (~26 years daily -> ~350 MB raw,
much smaller than the global 80+ GB collection).
"""
import os
import sys
import time
import subprocess

BASE = ("https://www.ncei.noaa.gov/erddap/griddap/ncdc_oisst_v2_avhrr"
        "_by_time_zlev_lat_lon.nc?time,sst")
LAT_MAX, LAT_MIN, LON_MIN, LON_MAX = 22.0, 0.0, -20.0, 20.0
OUT = "/home/ubuntu/west-africa-climate/data/raw/oisst_westafrica_daily.nc"


def main():
    if os.path.exists(OUT) and os.path.getsize(OUT) > 1e6:
        print("already exists:", OUT)
        return
    tmp = OUT + ".part"
    url = (f"{BASE}"
           f"&time[2000-01-01T00:00:00Z:1:2025-12-31T00:00:00Z]"
           f"&sst[(2000-01-01T00:00:00Z):1:(2025-12-31T00:00:00Z)]"
           f"[(-1):1:(0)]"
           f"[({LAT_MIN}):1:({LAT_MAX})]"
           f"[({LON_MIN}):1:({LON_MAX})]")
    print("URL:", url[:260], "...", flush=True)
    for attempt in range(4):
        r = subprocess.run(
            ["wget", "-q", "--timeout=180", "--tries=2", "-O", tmp, url],
            capture_output=True)
        if r.returncode == 0 and os.path.getsize(tmp) > 1e6:
            break
        print(f"retry {attempt+1} rc={r.returncode}", flush=True)
        time.sleep(5)
    if os.path.getsize(tmp) < 1e6:
        print("SST download failed", file=sys.stderr)
        sys.exit(1)
    os.replace(tmp, OUT)
    print("downloaded", round(os.path.getsize(OUT) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
