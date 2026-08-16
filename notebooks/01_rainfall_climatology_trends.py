# Notebook 01: Rainfall climatology and trends (CHIRPS v2.0 global monthly, 0.05°)
# Study area: West Africa 20W-20E, 0-22N. Period: 2000-2025.
# Memory notes: the subset is 439 MB on disk (float32, 312x440x800). We keep
# everything lazy (xarray/dask) and avoid full in-memory copies of the array.

import os, sys
sys.path.insert(0, '/home/ubuntu/west-africa-climate/src')
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy import stats

import wac_config as C
import wac_plot as P

# ----------------------------------------------------------------------
# 1. Load CHIRPS monthly rainfall for the study area (lazy)
# ----------------------------------------------------------------------
ds = xr.open_dataset(os.path.join(C.RAW, 'chirps_westafrica_monthly.nc'))
p = ds['precip']
print('CHIRPS loaded:', dict(p.sizes))
print('lat range:', float(p.lat.min()), '-', float(p.lat.max()),
      '| lon range:', float(p.lon.min()), '-', float(p.lon.max()))

parr = np.asarray(p)  # 439 MB — fits in 3.8 GB RAM once
years = pd.DatetimeIndex(p.time.values).year.values
months = pd.DatetimeIndex(p.time.values).month.values
tyears = np.arange(2000, 2026, dtype=float)

# Land mask: grid cells with any rainfall record
land = np.isfinite(parr).sum(axis=0) > 12

# ----------------------------------------------------------------------
# 2. Climatology: 12 monthly maps
# ----------------------------------------------------------------------
clim12 = np.nanmean(parr.reshape(26, 12, parr.shape[1], parr.shape[2]), axis=0)
del parr  # free memory before figures

fig = plt.figure(figsize=(11, 8.5))
fig.suptitle('CHIRPS v2.0 monthly climatology 2000–2025, West Africa (mm month$^{-1}$)',
             fontsize=12, y=0.995)
for m in range(12):
    ax = fig.add_subplot(3, 4, m + 1, projection=P.ccrs.PlateCarree())
    ax.set_extent(C.study_extent())
    ax.add_feature(P.cfeature.LAND.with_scale('110m'), facecolor='#e8e4d9', zorder=0)
    ax.add_feature(P.cfeature.OCEAN.with_scale('110m'), facecolor='#b8d4e3', zorder=0)
    ax.add_feature(P.cfeature.COASTLINE.with_scale('110m'), linewidth=0.6, zorder=3)
    ax.gridlines(draw_labels=False, linewidth=0.3, alpha=0.3, zorder=2)
    im = ax.pcolormesh(p.lon.values, p.lat.values,
                       np.ma.masked_invalid(clim12[m]), cmap='viridis',
                       transform=P.ccrs.PlateCarree(), zorder=2)
    ax.set_title(['J','F','M','A','M','J','J','A','S','O','N','D'][m], fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=fig.axes, shrink=0.62, label='mm month$^{-1}$')
fig.savefig(os.path.join(C.FIG, 'rainfall_climatology_maps.png'),
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved rainfall_climatology_maps.png')

# Zonal-mean latitude-band climatology
lat = np.asarray(p.lat.values)
fig, ax = plt.subplots(figsize=(9, 4.5))
region = np.nanmean(clim12, axis=(1, 2))
ax.plot(region, range(1, 13), 'o-', color='#1f77b4', linewidth=1.5,
        label='region mean (0–22N, 20W–20E)')
for name, (la, lb) in C.ZONES.items():
    mask = (lat >= la) & (lat <= lb)
    if mask.sum() == 0:
        continue
    band = np.nanmean(clim12[:, mask, :], axis=(1, 2))
    ax.plot(band, range(1, 13), 'o-', linewidth=1.3, label=name)
ax.invert_yaxis()
ax.set_xlabel('Rainfall (mm month$^{-1}$)')
ax.set_ylabel('Month')
ax.set_title('Regional and zonal-mean monthly rainfall climatology (2000–2025)')
ax.legend(fontsize=9, loc='lower left')
ax.grid(alpha=0.3, linewidth=0.4)
fig.savefig(os.path.join(C.FIG, 'rainfall_zonal_cycle.png'),
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved rainfall_zonal_cycle.png')
del clim12

# ----------------------------------------------------------------------
# 3. Annual totals and trend maps (mm/decade) with significance
#    Vectorized OLS: avoids per-cell Python loops over 352,000 cells.
# ----------------------------------------------------------------------
parr2 = np.asarray(ds['precip'])
annual = np.nansum(parr2.reshape(26, 12, parr2.shape[1], parr2.shape[2]), axis=1)
del parr2

n, h, w = annual.shape
X = np.vstack([np.ones(n), tyears]).T            # (2, 26)
A = np.linalg.lstsq(X, annual.reshape(n, h * w), rcond=None)[0]  # (2, h*w)
slope_yr = A[1].reshape(h, w)
resid = annual.reshape(n, h * w) - X @ A
mse = (resid ** 2).sum(axis=0) / (n - 2)
se = np.sqrt(mse / ((tyears - tyears.mean()) ** 2).sum())
se = se.reshape(h, w)
tstat = np.abs(slope_yr) / np.where(se > 0, se, np.inf)
from scipy.stats import t as tdist
pval = 2 * tdist.sf(tstat, n - 2)
anm = annual.reshape(n, h * w) - annual.reshape(n, h * w).mean(axis=0)
r2 = 1 - (resid ** 2).sum(axis=0) / (anm ** 2).sum(axis=0)
r2 = r2.reshape(h, w)
slope_dec = slope_yr * 120.0
# relative trend (%/decade of the 2000-2025 mean) — interpretable in both
# wet and dry regions (mm/decade scales with local climatology)
clim_annual = annual.mean(axis=0)
slope_pct = slope_dec / np.maximum(clim_annual, 50.0) * 100.0
# keep arid desert cells (mean annual < 100 mm) masked out
mask_arid = clim_annual < 100.0
sig = (pval < 0.05) & land & np.isfinite(slope_pct) & ~mask_arid
field = np.where(mask_arid, np.nan, slope_pct)

fig, ax, im = P.plot_field_map(
    np.asarray(p.lon.values), np.asarray(p.lat.values), field,
    cmap='RdBu_r', vmin=-40, vmax=40, units='%/decade',
    title='Annual rainfall trend, 2000–2025\n(% decade$^{-1}$ of 2000–2025 mean)',
    sig=sig, sig_label='significant (p < 0.05)')
fig.savefig(os.path.join(C.FIG, 'rainfall_trend_map.png'),
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved rainfall_trend_map.png')
del annual

# ----------------------------------------------------------------------
# 4. Trends at the four named points + zone means
# ----------------------------------------------------------------------
latv = np.asarray(p.lat.values); lonv = np.asarray(p.lon.values)
parr3 = np.asarray(ds['precip'])
annual2 = np.nansum(parr3.reshape(26, 12, parr3.shape[1], parr3.shape[2]), axis=1)
del parr3

pt_results = {}
print('\n=== Trends at named points (mm/decade) ===')
for name, (lon, lat0, zone) in C.POINTS.items():
    ts = annual2[:, np.argmin(np.abs(lat0 - latv)),
                 np.argmin(np.abs(lon - lonv))]
    b, a, r, pv, se2 = stats.linregress(tyears, ts)
    pt_results[name] = dict(trend_mm_dec=b * 120, r2=r * r, p=pv, zone=zone)
    print(f'{name:8s} ({zone:18s}): {b*120:+7.1f} mm/decade, R²={r*r:.2f}, p={pv:.3f}')

zone_results = {}
print('\n=== Zone-mean trends (mm/decade) ===')
for name, (la, lb) in C.ZONES.items():
    mask = (latv >= la) & (latv <= lb)
    zone_ts = np.nanmean(annual2[:, mask, :], axis=(1, 2))
    b, a, r, pv, se2 = stats.linregress(tyears, zone_ts)
    zone_results[name] = dict(trend_mm_dec=b * 120, r2=r * r, p=pv)
    print(f'{name:18s}: {b*120:+7.1f} mm/decade, R²={r*r:.2f}, p={pv:.3f}')

region_mean = np.nanmean(annual2, axis=(1, 2))
b, a, r, pv, se2 = stats.linregress(tyears, region_mean)
print(f'\nRegion-mean trend: {b*120:+.1f} mm/decade (R²={r*r:.2f}, p={pv:.3f})')

# ----------------------------------------------------------------------
# 5. Save summary to CSV
# ----------------------------------------------------------------------
os.makedirs(C.PROC, exist_ok=True)
summary = []
for name, (lon, lat0, zone) in C.POINTS.items():
    summary.append(dict(point=name, zone=zone, trend_mm_decade=pt_results[name]['trend_mm_dec'],
                        r_squared=pt_results[name]['r2'], p_value=pt_results[name]['p']))
for name, v in zone_results.items():
    summary.append(dict(point=None, zone=name, trend_mm_decade=v['trend_mm_dec'],
                        r_squared=v['r2'], p_value=v['p']))
summary.append(dict(point='Region mean', zone='0-22N',
                    trend_mm_decade=float(b * 120), r_squared=float(r * r),
                    p_value=float(pv)))
pd.DataFrame(summary).to_csv(os.path.join(C.PROC, 'summary_trends.csv'), index=False)

df_out = pd.DataFrame({'year': list(tyears.astype(int)), 'region_annual_mm': region_mean})
for name, (lon, lat0, zone) in C.POINTS.items():
    df_out[name] = annual2[:, np.argmin(np.abs(lat0 - latv)),
                           np.argmin(np.abs(lon - lonv))]
df_out.to_csv(os.path.join(C.PROC, 'annual_totals.csv'), index=False)
print('\nsaved summary_trends.csv and annual_totals.csv')
