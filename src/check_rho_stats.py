"""Reproduce NB03's rho using a sample of rainfall cells (not full grid)
to see if NB03's detrend produces sensible anomalies."""
import os
import numpy as np
import pandas as pd
import xarray as xr

RAW = '/home/ubuntu/west-africa-climate/data/raw'
sst = xr.open_dataset(os.path.join(RAW, 'oisst_monmean_full.nc'),
                      chunks={'time': 48})
lon = np.asarray(sst.lon.values)
sst = sst.assign_coords(lon=np.where(lon > 180, lon - 360, lon)).sortby('lon').sortby('lat')
sst = sst.sel(lon=slice(-40, 40), lat=slice(-10, 25),
              time=slice('2000-01-01', '2025-12-31'))
s = np.asarray(sst['sst'], dtype=np.float32)
s_t = pd.DatetimeIndex(sst.time.values)
lon_g, lat_g = np.meshgrid(np.asarray(sst.lon.values), np.asarray(sst.lat.values))
gm = (lon_g >= -10) & (lon_g <= 10) & (lat_g >= -5) & (lat_g <= 6)
gog_raw = np.nanmean(s[:, gm], axis=1)

# NB03-style in-place detrend on s
ny, m = 26, 12
n = s.shape[0]
clim = np.nanmean(s.reshape(ny, m, *s.shape[1:]), axis=1)
ty_c = np.arange(n, dtype=float) - (n - 1) / 2.0
scale = (ty_c ** 2).sum()
trend = np.zeros(s.shape[1:], dtype=np.float64)
for y in range(ny):
    b = s[y*m:(y+1)*m]
    b -= np.repeat(clim[y:y+1], m, axis=0)
    trend += np.nansum(b * ty_c[y*m:(y+1)*m].reshape(-1, *([1]*(b.ndim-1))), axis=0)
    s[y*m:(y+1)*m] = b
trend /= scale
intercept = np.zeros(s.shape[1:], dtype=np.float64)
for y in range(ny):
    b = s[y*m:(y+1)*m]
    b -= trend * ty_c[y*m:(y+1)*m].reshape(-1, *([1]*(b.ndim-1)))
    intercept += np.nansum(b, axis=0)
    s[y*m:(y+1)*m] = b
intercept /= n
for y in range(ny):
    s[y*m:(y+1)*m] -= intercept
gog_d = np.nanmean(s[:, gm], axis=1)
print('detrended GoG stats: mean %.4f (expect ~0), std %.3f, range [%.2f, %.2f]' %
      (np.nanmean(gog_d), np.nanstd(gog_d), np.nanmin(gog_d), np.nanmax(gog_d)))

# rainfall at 3 sample points
p = xr.open_dataset(os.path.join(RAW, 'chirps_westafrica_monthly.nc'),
                    chunks={'time': 12})  # smaller chunks
plat = np.asarray(p.lat.values); plon = np.asarray(p.lon.values)
pts = [(4.5, 0.0, 'coast'), (7.2, 3.4, 'forest'), (14.0, 0.0, 'sahel')]
common = pd.DatetimeIndex(sorted(set(s_t) & set(p.time.values)))
pi = p.time.values.searchsorted(common, side='right') - 1
for la, lo, name in pts:
    i, j = np.argmin(np.abs(plat - la)), np.argmin(np.abs(plon - lo))
    rr = np.asarray(p['precip'][:, i, j].values, dtype=np.float32)[
        np.asarray(pd.DatetimeIndex(p.time.values).get_indexer(common))]
    # NB03-style detrend
    rr = rr.astype(np.float64)
    ny2 = rr.shape[0] // m
    clim2 = np.nanmean(rr.reshape(ny2, m), axis=1)
    rr -= np.repeat(clim2, m)
    trend2 = np.nansum(rr * ty_c) / scale
    intercept2 = np.nanmean(rr - trend2 * ty_c)
    rr -= trend2 * ty_c + intercept2
    r = np.corrcoef(rr[np.isfinite(rr) & np.isfinite(gog_d)],
                    gog_d[np.isfinite(rr) & np.isfinite(gog_d)])[0, 1]
    print(f'{name}: corr = {r:+.3f}')
