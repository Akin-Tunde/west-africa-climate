"""Download and subset NCEP Reanalysis 1 monthly uwnd/vwnd (850hPa) + slp.
Fetches only the 2000-2025 period over the West Africa domain so that the
resulting files are small (fits in the 3.8 GB RAM sandbox).
"""
import os
import numpy as np
import netCDF4

BASE = "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis/Monthlies"
URLS = {
    "u": f"{BASE}/pressure/uwnd.mon.mean.nc",
    "v": f"{BASE}/pressure/vwnd.mon.mean.nc",
    "slp": f"{BASE}/surface/slp.mon.mean.nc",
}
LOCAL = {
    "u": "/tmp/ncep_uwnd_full.nc",
    "v": "/tmp/ncep_vwnd_full.nc",
    "slp": "/tmp/ncep_slp_full.nc",
}
OUTDIR = "/home/ubuntu/west-africa-climate/data/raw"
LAT_MIN, LAT_MAX = 0.0, 22.5
LON_MIN, LON_MAX = -22.0, 22.0
YEAR_MIN, YEAR_MAX = 2000, 2025
LEVEL = 850.0  # hPa
VARNAME = {"u": "uwnd", "v": "vwnd", "slp": "slp"}


def subset(varname, out):
    if os.path.exists(out):
        print(f"skip {out}")
        return
    url = URLS[varname]
    local_tmp = LOCAL[varname]
    if not os.path.exists(local_tmp):
        rc = os.system(f"wget -c -q --timeout=120 --tries=5 -O {local_tmp} {url}")
        if rc != 0:
            raise RuntimeError(f"wget failed for {url}")

    src = netCDF4.Dataset(local_tmp)
    times = netCDF4.num2date(src.variables["time"][:],
                             src.variables["time"].units)
    years = np.array([t.year for t in times])
    idx = np.where((years >= YEAR_MIN) & (years <= YEAR_MAX))[0]
    if len(idx) == 0:
        raise RuntimeError("no matching years")

    latv = np.asarray(src.variables["lat"][:])
    lonv = np.asarray(src.variables["lon"][:])
    asc = np.argsort(latv)
    latv = latv[asc]
    lon_asc = np.argsort(lonv)
    lonv = lonv[lon_asc]
    lat_idx = np.where((latv >= LAT_MIN) & (latv <= LAT_MAX))[0]
    lon_idx = np.where((lonv >= LON_MIN) & (lonv <= LON_MAX))[0]

    var = src.variables[VARNAME[varname]]
    if var.ndim == 4:  # time, level, lat, lon
        lv = np.asarray(src.variables["level"][:])
        lvl_idx = int(np.argmin(np.abs(lv - LEVEL)))
        print(f"{varname}: level={lv[lvl_idx]}hPa, {len(idx)} months, "
              f"{len(lat_idx)} lats, {len(lon_idx)} lons")

    out_ds = netCDF4.Dataset(out, "w")
    out_ds.createDimension("time", len(idx))
    out_ds.createDimension("lat", len(lat_idx))
    out_ds.createDimension("lon", len(lon_idx))
    tv = out_ds.createVariable("time", "f8", ("time",))
    tv[:] = netCDF4.date2num([times[i] for i in idx],
                             src.variables["time"].units)
    tv.units = src.variables["time"].units
    lavo = out_ds.createVariable("lat", "f8", ("lat",))
    lavo[:] = latv[lat_idx]
    lavo.units = "degrees_north"
    lono = out_ds.createVariable("lon", "f8", ("lon",))
    lono[:] = lonv[lon_idx]
    lono.units = "degrees_east"
    name = "u_wind" if varname == "u" else ("v_wind" if varname == "v" else "slp")
    dvo = out_ds.createVariable(name, "f4", ("time", "lat", "lon"),
                                zlib=True, complevel=4)
    for att in ("units", "long_name", "_FillValue"):
        if att in var.ncattrs():
            dvo.setncattr(att, var.getncattr(att))

    n = 0
    for i in idx:
        if var.ndim == 4:
            row = np.asarray(var[i, lvl_idx, lat_idx, lon_idx],
                             dtype=np.float32)
        else:
            row = np.asarray(var[i, lat_idx, lon_idx], dtype=np.float32)
        dvo[n] = row
        n += 1
        if n % 48 == 0:
            print(f"  {n}/{len(idx)} months")
    out_ds.close()
    src.close()
    print(f"done {out} ({os.path.getsize(out)//10**6} MB)")


if __name__ == "__main__":
    for vn, fn in (("u", "ncep_u850_2000_2025.nc"),
                   ("v", "ncep_v850_2000_2025.nc"),
                   ("slp", "ncep_slp_2000_2025.nc")):
        try:
            subset(vn, os.path.join(OUTDIR, fn))
        except Exception as e:
            print(f"ERROR {vn}: {e}")
