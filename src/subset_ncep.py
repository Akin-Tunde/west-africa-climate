"""Subset the now-complete NCEP full files to the West Africa window
(2000-2025, 0-22.5N, -22-22E). Runs as a one-off after download_ncep.py
finishes the global downloads to /tmp."""
import os
import numpy as np
import netCDF4

SRC = {
    "u": "/tmp/ncep_uwnd_full.nc",
    "v": "/tmp/ncep_vwnd_full.nc",
    "slp": "/tmp/ncep_slp_full.nc",
}
OUTDIR = "/home/ubuntu/west-africa-climate/data/raw"
OUT = {"u": "ncep_u850_wide_2000_2025.nc", "v": "ncep_v850_wide_2000_2025.nc",
       "slp": "ncep_slp_wide_2000_2025.nc"}
LAT_MIN, LAT_MAX = -2.5, 27.5
LON_MIN, LON_MAX = -27.5, 37.5
YEAR_MIN, YEAR_MAX = 2000, 2025
LEVEL = 850.0
VARNAME = {"u": "uwnd", "v": "vwnd", "slp": "slp"}


def subset(varname):
    out = os.path.join(OUTDIR, OUT[varname])
    if os.path.exists(out):
        print(f"skip {out}")
        return
    src_path = SRC[varname]
    if not os.path.exists(src_path):
        print(f"missing {src_path}")
        return
    src = netCDF4.Dataset(src_path)
    times = netCDF4.num2date(src.variables["time"][:],
                             src.variables["time"].units)
    years = np.array([t.year for t in times])
    idx = np.where((years >= YEAR_MIN) & (years <= YEAR_MAX))[0]
    latv = np.sort(np.asarray(src.variables["lat"][:]))
    lonv = np.sort(np.asarray(src.variables["lon"][:]))
    lat_idx = np.where((latv >= LAT_MIN) & (latv <= LAT_MAX))[0]
    lon_idx = np.where((lonv >= LON_MIN) & (lonv <= LON_MAX))[0]
    var = src.variables[VARNAME[varname]]
    lvl_idx = None
    if var.ndim == 4:
        lv = np.asarray(src.variables["level"][:])
        lvl_idx = int(np.argmin(np.abs(lv - LEVEL)))
        print(f"{varname}: {len(idx)} months, {len(lat_idx)} lats, "
              f"{len(lon_idx)} lons, level={lv[lvl_idx]}hPa")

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
    for vn in ("u", "v", "slp"):
        subset(vn)
