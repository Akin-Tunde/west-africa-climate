"""Independent check: CTI (Nino-3.4 detrended anomaly) vs Sahel (10-20N)
rainfall anomaly, lags -6..+6, with grand-climatology detrending."""
import numpy as np
import pandas as pd
import xarray as xr

RAW = '/home/ubuntu/west-africa-climate/data/raw'

def grand_detrend(a):
    n = a.shape[0]
    ny, m = n // 12, 12
    clim = np.nanmean(a.reshape(ny, m, *a.shape[1:]), axis=0)
    a = a - np.tile(clim, (ny,) + tuple([1] * (a.ndim - 1)))
    ty = np.arange(n, dtype=float)
    ty_c = ty - ty.mean()
    tr = np.nansum(a * ty_c.reshape(-1, *([1] * (a.ndim - 1))), axis=0) / \
        (ty_c ** 2).sum()
    ic = np.nanmean(a - tr * ty.reshape(-1, *([1] * (a.ndim - 1))), axis=0)
    return a - tr * ty.reshape(-1, *([1] * (a.ndim - 1))) - ic

sst = xr.open_dataset(f'{RAW}/oisst_monmean_full.nc', chunks={'time': 48})
lon = np.asarray(sst.lon.values)
sst = sst.assign_coords(lon=np.where(lon > 180, lon - 360, lon)).sortby(
    'lon').sortby('lat')
sst = sst.sel(lon=slice(-170, -120), lat=slice(-5, 5),
              time=slice('2000-01-01', '2025-12-31'))
cti_raw = np.asarray(sst['sst'], dtype=np.float32)
cti = cti_raw.mean(axis=(1, 2))
del cti_raw
cti = grand_detrend(cti)

p = xr.open_dataset(f'{RAW}/chirps_westafrica_monthly.nc')
r = np.asarray(p['precip'], dtype=np.float32)
plat = np.asarray(p.lat.values)
sah = (plat >= 10) & (plat <= 20)
sah_idx = np.nanmean(r[:, sah, :], axis=(1, 2))
del r
sah_idx = grand_detrend(sah_idx)

print('CTI-Sahel monthly lag correlations (positive lag = CTI leads):')
for k in range(-6, 7):
    if k >= 0:
        a, b = cti[:len(sah_idx) - k], sah_idx[k:]
    else:
        a, b = cti[-k:], sah_idx[:len(sah_idx) + k]
    m = np.isfinite(a) & np.isfinite(b)
    r_, = [np.corrcoef(a[m], b[m])[0, 1]]
    print(f'  lag {k:+3d}: r = {r_:+.3f}')

# also JJAS-mean comparison (standard ENSO-Sahel)
jjas_idx = np.array([6, 7, 8, 9])
years = np.arange(2000, 2026)
cti_jjas = np.nanmean(cti.reshape(26, 12)[:, jjas_idx], axis=1)
# Sahel JAS rainfall total per year (anomaly)
sah_jas = np.nanmean(sah_idx.reshape(26, 12)[:, [7, 8]], axis=1)
rr = np.corrcoef(cti_jjas, sah_jas)[0, 1]
print(f'\nCTI JJAS mean vs Sahel JAS rainfall: r = {rr:+.3f}')
print('warmest CTI JJAS years:', years[np.argsort(cti_jjas)[-3:]])
print('coldest CTI JJAS years:', years[np.argsort(cti_jjas)[:3]])
