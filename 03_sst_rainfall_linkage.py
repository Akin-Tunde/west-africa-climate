# Notebook 03: SST-rainfall teleconnections
# Data: NOAA OISST v2.1 high-resolution monthly mean (PSL mirror); CHIRPS v2.0
# global monthly 0.05. Detrended monthly anomalies, 2000-2025.
# Analyses:
#   (a) GoG SST vs detrended CHIRPS rainfall correlation map (significance)
#   (b) Lead-lag cross-correlation: Nino-3.4 cold-tongue index vs Sahel rainfall
#   (c) Example warm vs cold cold-tongue years with rainfall anomaly maps

import os, sys
sys.path.insert(0, '/home/ubuntu/west-africa-climate/src')
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy import stats

import wac_config as C
import wac_plot as P
import wac_stats as S

# ----------------------------------------------------------------------
# 1. Load datasets
# ----------------------------------------------------------------------
# SST: monthly OISST v2.1 high-res from PSL (downloaded to /tmp or RAW)
sst_path = os.path.join(C.RAW, 'oisst_monmean_full.nc')
if not os.path.exists(sst_path):
    sst_path = '/tmp/oisst_monmean.nc'
if not os.path.exists(sst_path):
    sst_path = '/tmp/oisst_monmean_full.nc'
ds_sst = xr.open_dataset(sst_path, chunks={'time': 48})
lon = np.asarray(ds_sst.lon.values)
if (lon > 180).any():
    ds_sst = ds_sst.assign_coords(lon=np.where(lon > 180, lon - 360, lon))
    ds_sst = ds_sst.sortby('lon').sortby('lat')
ds_sst = ds_sst.sel(lon=slice(-40, 40), lat=slice(-10, 25),
                    time=slice('2000-01-01', '2025-12-31'))
sst = ds_sst['sst']
sst_t = pd.DatetimeIndex(sst.time.values)
sst_arr = np.asarray(sst, dtype=np.float32)  # (time, lat, lon)

# Rainfall: CHIRPS monthly, study area
ds_r = xr.open_dataset(os.path.join(C.RAW, 'chirps_westafrica_monthly.nc'),
                       chunks={'time': 48})
p = ds_r['precip']
p_arr = np.asarray(p, dtype=np.float32)
p_t = pd.DatetimeIndex(p.time.values)
plon = np.asarray(p.lon.values); plat = np.asarray(p.lat.values)
# align time axis
common = pd.DatetimeIndex(sorted(set(sst_t) & set(p_t)))
si = sst_t.get_indexer(common); pi = p_t.get_indexer(common)
sst_a = sst_arr[si]; p_a = p_arr[pi]

# ----------------------------------------------------------------------
# 2. Detrended monthly anomalies
# ----------------------------------------------------------------------
def anom_detrend(a):
    """Climatological anomaly with linear trend removed (vectorized)."""
    n, m = a.shape[0], 12
    clim = np.nanmean(a.reshape(n // m, m, *a.shape[1:]), axis=1)
    anom = a - np.repeat(clim, m, axis=0)
    ty = np.arange(n, dtype=float)
    # least-squares detrend per cell, vectorized via lstsq on the good cells
    mask = np.isfinite(anom)
    ty_c = ty - ty.mean()
    scale = (ty_c ** 2).sum()
    trend = np.nansum(anom * ty_c[:, None, None], axis=0) / scale
    intercept = np.nanmean(anom - trend * ty[:, None, None], axis=0)
    anom -= trend * ty[:, None, None]
    anom -= intercept
    return anom

def detrend_inplace(a):
    """Grand-climatology anomaly + per-cell linear detrend, memory-safe."""
    n, m = a.shape[0], 12
    ny = n // m
    clim = np.nanmean(a.reshape(ny, m, *a.shape[1:]), axis=0)  # (12, ...)
    a -= np.tile(clim, (ny, 1, 1))
    ty = np.arange(n, dtype=float)
    ty_c = ty - ty.mean()
    scale = (ty_c ** 2).sum()
    trend = np.zeros(a.shape[1:], dtype=np.float64)
    for y in range(ny):
        trend += np.nansum(
            a[y * m:(y + 1) * m] *
            ty_c[y * m:(y + 1) * m].reshape(-1, *([1] * (a.ndim - 1))),
            axis=0)
    trend /= scale
    intercept = np.zeros(a.shape[1:], dtype=np.float64)
    for y in range(ny):
        intercept += np.nansum(
            a[y * m:(y + 1) * m] -
            trend * ty_c[y * m:(y + 1) * m].reshape(
                -1, *([1] * (a.ndim - 1))), axis=0)
    intercept /= n
    for y in range(ny):
        block = a[y * m:(y + 1) * m]
        block -= trend * ty_c[y * m:(y + 1) * m].reshape(
            -1, *([1] * (block.ndim - 1)))
        block -= intercept
        a[y * m:(y + 1) * m] = block
    return a

# Gulf of Guinea mask (needed before SST indices)
GOG = {'lon': (-10, 10), 'lat': (-5, 6)}
_lon, _lat = np.meshgrid(np.asarray(ds_sst.lon.values),
                           np.asarray(ds_sst.lat.values))
gog_mask = ((_lon >= GOG['lon'][0]) & (_lon <= GOG['lon'][1]) &
            (_lat >= GOG['lat'][0]) & (_lat <= GOG['lat'][1]))

# sequential processing to stay within RAM: SST first, then rainfall
sst_d = anom_detrend(sst_a)
gog_mean = np.nanmean(sst_d[:, gog_mask], axis=1)  # GoG SST index
# CTI computed right away while sst_d is still in memory
del sst_a, sst_arr, p_arr
ct_lon = (ds_sst.lon >= -170) & (ds_sst.lon <= -120)
ct_lat = (ds_sst.lat >= -5) & (ds_sst.lat <= 5)
# Lazy-reload the global OISST file restricted to the Nino-3.4 window
# (the study-area subset above does not cover the equatorial Pacific)
# sst_path is the raw 0-360 file; Nino-3.4 (170W-120W) = 190-240E
_ds_ct = xr.open_dataset(sst_path, chunks={'time': 48}).sel(
    lon=slice(190, 240), lat=slice(-5, 5), time=slice('2000-01-01', '2025-12-31'))
_ct = np.asarray(_ds_ct['sst'], dtype=np.float32)
del _ds_ct
cti = _ct.mean(axis=(1, 2))  # raw mean over Nino-3.4
detrend_inplace(_ct)  # anomalies + detrend in place
cti = _ct.mean(axis=(1, 2))  # detrended CTI
del _ct

p_d = detrend_inplace(p_a)
p_a = None

# ----------------------------------------------------------------------
# 3. (a) Correlation: GoG SST vs rainfall, with significance shading
# ----------------------------------------------------------------------
# vectorized Pearson correlation between each rainfall cell and the GoG SST index
valid = np.isfinite(p_d)
common = np.isfinite(gog_mean)
pg = np.where(valid, p_d, np.nan)
pg = pg - np.nanmean(pg, axis=0)
gm = gog_mean[common].mean()
gd = gog_mean - gm
# column-wise correlation
num = np.nansum(pg * gd[:, None, None], axis=0)
den = np.sqrt(np.nansum(pg ** 2, axis=0)) * np.sqrt((gd ** 2).sum())
rho = np.where(den > 0, num / den, np.nan)
# significance: two-tailed t-test, df = n_common - 2
n_common = common.sum()
se = np.sqrt((1 - rho ** 2) / (n_common - 2))
tv = np.abs(rho) / np.where(se > 0, se, np.inf)
from scipy.stats import t as tdist
pval = 2 * tdist.sf(tv, n_common - 2)
sig = (pval < 0.05) & np.isfinite(rho) & valid.all(axis=0)

fig, ax, im = P.plot_field_map(
    plon, plat, rho, cmap='RdBu_r', vmin=-0.6, vmax=0.6,
    title='Correlation: Gulf of Guinea SST vs detrended monthly rainfall (2000–2025)',
    cbar_label='Pearson r', sig=sig, sig_label='p < 0.05')
fig.savefig(os.path.join(C.FIG, 'sst_rainfall_correlation_map.png'),
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved sst_rainfall_correlation_map.png')

# ----------------------------------------------------------------------
# 4. (b) Cold-tongue index lead-lag vs Sahel rainfall
# ----------------------------------------------------------------------
# CTI: Nino-3.4 region (5S-5N, 170W-120W) detrended anomaly (section 2)
# Sahel band rainfall index (10-20N, -20-20E)
sah = (plat >= 10) & (plat <= 20)
sah_idx = np.nanmean(p_d[:, sah, :], axis=(1, 2))

print('\n=== Lead-lag: CTI (lead +k means CTI k months earlier) ===')
lags, corr, pcorr = [], [], []
for k in range(-3, 4):
    a = cti[:len(sah_idx) - abs(k)] if k >= 0 else cti[abs(k):]
    b = sah_idx[abs(k):] if k >= 0 else sah_idx[:len(sah_idx) - abs(k)]
    r, pv = S.pearson_r(a, b)
    lags.append(k); corr.append(r); pcorr.append(pv)
    print(f'lag {k:+d} month(s): r = {r:+.3f}, p = {pv:.3f}')

fig, ax = plt.subplots(figsize=(7.5, 4.2))
bars = ax.bar([f'{k:+d}' for k in lags], corr,
              color=['#d62728' if (r < 0 and p < 0.05) or (r > 0 and p < 0.05)
                     else '#9edae5' for r, p in zip(corr, pcorr)])
ax.axhline(0, color='k', linewidth=0.5)
for bar, r, p in zip(bars, corr, pcorr):
    ax.text(bar.get_x() + bar.get_width() / 2, r + (0.015 if r >= 0 else -0.03),
            f'{r:+.2f}', ha='center', fontsize=8)
ax.set_xlabel('Lag of Sahel rainfall relative to CTI (months)')
ax.set_ylabel('Pearson r (detrended anomalies)')
ax.set_title('Cold-tongue index (Niño-3.4) vs Sahel (10–20°N) rainfall, lags −3…+3 months')
ax.grid(alpha=0.3, linewidth=0.4, axis='y')
fig.tight_layout()
fig.savefig(os.path.join(C.FIG, 'cold_tongue_lag.png'),
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved cold_tongue_lag.png')

# ----------------------------------------------------------------------
# 5. (c) Example warm vs cold CT years + rainfall anomaly maps
# ----------------------------------------------------------------------
# sst_d was freed for memory; use the CTI time series (already computed)
ct_annual = np.nanmean(cti.reshape(26, 12), axis=1)  # annual mean CTI, 26 years
# annual (JJAS-style full-year) rainfall anomaly maps per year
sah_annual = np.zeros((26, *p_d.shape[1:]), dtype=np.float32)
for y in range(26):
    sah_annual[y] = np.nanmean(p_d[y * 12:(y + 1) * 12], axis=0)
yrs = np.arange(2000, 2026)
warm_y = yrs[np.argsort(ct_annual)[-3:]]
cold_y = yrs[np.argsort(ct_annual)[:3]]
print('\nWarmest CT years:', warm_y, '| Coldest CT years:', cold_y)

fig, axes = plt.subplots(2, 3, figsize=(13, 6.6),
                         subplot_kw={'projection': P.ccrs.PlateCarree()})
for row, (yrs2, tag) in enumerate([(cold_y, 'cold-tongue years'),
                                   (warm_y, 'warm cold-tongue years')]):
    for col, y in enumerate(yrs2):
        ax = axes[row, col]
        ax.set_extent(C.study_extent())
        ax.add_feature(P.cfeature.LAND.with_scale('110m'), facecolor='#e8e4d9', zorder=0)
        ax.add_feature(P.cfeature.OCEAN.with_scale('110m'), facecolor='#b8d4e3', zorder=0)
        ax.add_feature(P.cfeature.COASTLINE.with_scale('110m'), linewidth=0.6, zorder=3)
        gl = ax.gridlines(draw_labels=False, linewidth=0.3, alpha=0.3, zorder=2)
        yr_idx = np.where(yrs == y)[0][0]
        im = ax.pcolormesh(plon, plat,
                           np.ma.masked_invalid(sah_annual[yr_idx]),
                           cmap='RdYlGn', vmin=-400, vmax=400,
                           transform=P.ccrs.PlateCarree(), zorder=2)
        ax.set_title(f'{y} — Sahel rainfall anomaly (mm yr$^{-1}$)', fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
fig.suptitle('Sahel rainfall anomalies in the coldest vs warmest cold-tongue years '
             '(2000–2025, detrended)', fontsize=11, y=1.005)
fig.colorbar(im, ax=axes, shrink=0.78, label='mm yr$^{-1}$', pad=0.02)
fig.tight_layout()
fig.savefig(os.path.join(C.FIG, 'cold_tongue_example_years.png'),
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved cold_tongue_example_years.png')

# ----------------------------------------------------------------------
# 6. Summary stats
# ----------------------------------------------------------------------
summary = dict(
    gog_sst_corr_max=float(np.nanmax(rho)),
    gog_sst_corr_min=float(np.nanmin(rho)),
    lag_corr={k: float(r) for k, r in zip(lags, corr)},
    warm_years=[int(y) for y in warm_y],
    cold_years=[int(y) for y in cold_y],
)
import json
with open(os.path.join(C.PROC, 'summary_sst.json'), 'w') as f:
    json.dump(summary, f, indent=2)
print('\nsummary_sst.json written')
print('CTI-Sahel lag-0 r:', corr[3], '| lag +1 r:', corr[4], '| lag -1 r:', corr[2])
