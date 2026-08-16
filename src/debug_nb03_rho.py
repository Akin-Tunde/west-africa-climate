"""Debug NB03 rho: compute GoG-rainfall correlation independently and compare."""
import os
import numpy as np
import pandas as pd
import xarray as xr

RAW = '/home/ubuntu/west-africa-climate/data/raw'
sst = xr.open_dataset(os.path.join(RAW, 'oisst_monmean_full.nc'),
                      chunks={'time': 48})
lon = np.asarray(sst.lon.values)
if (lon > 180).any():
    sst = sst.assign_coords(lon=np.where(lon > 180, lon - 360, lon))
    sst = sst.sortby('lon').sortby('lat')
sst = sst.sel(lon=slice(-40, 40), lat=slice(-10, 25),
              time=slice('2000-01-01', '2025-12-31'))
s = np.asarray(sst['sst'], dtype=np.float32)
s_t = pd.DatetimeIndex(sst.time.values)

p = xr.open_dataset(os.path.join(RAW, 'chirps_westafrica_monthly.nc'),
                    chunks={'time': 48})
r = np.asarray(p['precip'], dtype=np.float32)
p_t = pd.DatetimeIndex(p.time.values)

common = pd.DatetimeIndex(sorted(set(s_t) & set(p_t)))
s = s[s_t.get_indexer(common)]
r = r[p_t.get_indexer(common)]
n = s.shape[0]
print('n =', n)

# independent detrend: clim + per-cell OLS, no in-place tricks
def detrend(a):
    ny = n // 12
    clim = np.nanmean(a.reshape(ny, 12, *a.shape[1:]), axis=1)
    anom = a - np.repeat(clim, 12, axis=0)
    ty = np.arange(n, dtype=float)
    ty_c = ty - ty.mean()
    scale = (ty_c ** 2).sum()
    trend = np.nansum(anom * ty_c.reshape(-1, *([1] * (anom.ndim - 1))),
                      axis=0) / scale
    intercept = np.nanmean(anom - trend * ty.reshape(-1, *([1] * (anom.ndim - 1))),
                           axis=0)
    return anom - trend * ty.reshape(-1, *([1] * (anom.ndim - 1))) - intercept

sd = detrend(s)
rd = detrend(r)
lon_g, lat_g = np.meshgrid(np.asarray(sst.lon.values), np.asarray(sst.lat.values))
gm = (lon_g >= -10) & (lon_g <= 10) & (lat_g >= -5) & (lat_g <= 6)
gog = np.nanmean(sd[:, gm], axis=1)
print('gog mean range:', np.nanmin(gog), np.nanmax(gog),
      'corr gog vs rain at Lagos-ish cell:', end=' ')
# sample cells: coast (4N, 0E), forest (7N, 3E), sahel (14N, 0E)
def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 20:
        return np.nan
    a, b = a[m], b[m]
    return np.corrcoef(a, b)[0, 1]

latv = np.asarray(p.lat.values)
lonv = np.asarray(p.lon.values)
for (la, lo, name) in [(4.5, 0.0, 'coast'), (7.2, 3.4, 'forest'), (14.0, 0.0, 'sahel')]:
    i, j = np.argmin(np.abs(latv - la)), np.argmin(np.abs(lonv - lo))
    print(f'{name}: {corr(rd[:, i, j], gog):+.3f}', end='  ')
print()

# also print fraction of grid with |r|>0.1 and sign
rho_full = np.zeros(rd.shape[1:])
valid = np.isfinite(rd)
rg = np.where(valid, rd, np.nan) - np.nanmean(np.where(valid, rd, np.nan), axis=0)
gd = gog - np.nanmean(gog)
num = np.nansum(rg * gd.reshape(-1, 1, 1), axis=0)
den = np.sqrt(np.nansum(rg ** 2, axis=0)) * np.sqrt((gd ** 2).sum())
rho_full = np.where(den > 0, num / den, np.nan)
from scipy.stats import t as tdist
se = np.sqrt((1 - rho_full ** 2) / (np.isfinite(gog).sum() - 2))
pv = 2 * tdist.sf(np.abs(rho_full) / np.where(se > 0, se, np.inf),
                  np.isfinite(gog).sum() - 2)
sig = (pv < 0.05) & np.isfinite(rho_full) & valid.all(axis=0)
print('rho stats: mean', np.nanmean(rho_full), '| median', np.nanmedian(rho_full),
      '| sig fraction of land:', sig.sum() / valid.all(axis=0).sum())
