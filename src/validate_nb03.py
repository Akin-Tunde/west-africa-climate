"""Validate NB03 result using lazy per-point loading (no big arrays).
Compares NB03's in-place yearly-block detrend against a reference
(seasonal anomaly + scipy linregress trend removal)."""
import os
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

RAW = '/home/ubuntu/west-africa-climate/data/raw'

sst = xr.open_dataset(os.path.join(RAW, 'oisst_monmean_full.nc'),
                      chunks={'time': 48})
lon = np.asarray(sst.lon.values)
sst = sst.assign_coords(lon=np.where(lon > 180, lon - 360, lon)).sortby(
    'lon').sortby('lat')
sst = sst.sel(lon=slice(-40, 40), lat=slice(-10, 25),
              time=slice('2000-01-01', '2025-12-31'))
s = np.asarray(sst['sst'], dtype=np.float32)
st = pd.DatetimeIndex(sst.time.values)
lon_g, lat_g = np.meshgrid(np.asarray(sst.lon.values),
                           np.asarray(sst.lat.values))
gm = (lon_g >= -10) & (lon_g <= 10) & (lat_g >= -5) & (lat_g <= 6)

n = s.shape[0]; ny = 26; m = 12
# ---- NB03-style in-place detrend on GoG mean ----
gog_raw = np.nanmean(s[:, gm], axis=1)
g = gog_raw.copy()
clim = np.nanmean(g.reshape(ny, m), axis=1)
ty_c = np.arange(n, dtype=float) - (n - 1) / 2.0
scale = (ty_c ** 2).sum()
g -= np.repeat(clim, m)
tr = np.nansum(g * ty_c) / scale
ic = np.nanmean(g - tr * ty_c)
g -= tr * ty_c + ic
print('NB03-style GoG: mean %.4f, std %.3f' % (g.mean(), g.std()))

def fill_nan(a):
    a = a.copy()
    clim = np.nanmean(a.reshape(ny, m), axis=0)
    bad = np.isnan(a)
    if bad.all():
        return a
    # fill NaN with the annual clim mean
    a[bad] = np.tile(clim, ny)[bad]
    return a

def nb03_detrend_pt(a):
    a = fill_nan(a).astype(np.float64)
    c = np.nanmean(a.reshape(ny, m), axis=0)
    a -= np.tile(c, ny)
    tr = np.nansum(a * ty_c) / scale
    ic = np.nanmean(a - tr * ty_c)
    return a - tr * ty_c - ic

def ref_detrend_pt(a):
    a = fill_nan(a).astype(np.float64)
    c = np.nanmean(a.reshape(ny, m), axis=0)
    a = a - np.tile(c, ny)
    lr = stats.linregress(np.arange(n), a)
    return a - (lr.slope * np.arange(n) + lr.intercept)
    return a

p = xr.open_dataset(os.path.join(RAW, 'chirps_westafrica_monthly.nc'))
plat = np.asarray(p.lat.values); plon = np.asarray(p.lon.values)
common = pd.DatetimeIndex(sorted(set(st) & set(pd.DatetimeIndex(p.time.values))))

pts = [(5.0, 3.0, 'S-Ghana'), (7.2, 3.4, 'Nigeria-forest'),
       (11.0, -7.5, 'W-Guinea'), (14.0, 0.0, 'Sahel'),
       (16.0, 10.0, 'Sahel-E'), (8.0, 1.0, 'Togo')]
print('\npoint | NB03-style r | reference r (linregress)')
for la, lo, name in pts:
    i = int(np.argmin(np.abs(plat - la))); j = int(np.argmin(np.abs(plon - lo)))
    rr = np.asarray(p['precip'][:, i, j].values)
    if np.isnan(rr).all():
        print(f'{name}: ALL-NaN, skip')
        continue
    g1 = nb03_detrend_pt(rr)
    g2 = ref_detrend_pt(rr)
    m1 = np.isfinite(g1) & np.isfinite(g)
    r1 = np.corrcoef(g1[m1], g[m1])[0, 1]
    m2 = np.isfinite(g2) & np.isfinite(g)
    r2 = np.corrcoef(g2[m2], g[m2])[0, 1]
    print(f'{name:14s} | {r1:+.3f}        | {r2:+.3f}')
