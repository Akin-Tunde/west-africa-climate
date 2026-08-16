# Notebook 05: Synthesis panel — the one-slide summary figure
# Left: annual rainfall trend map (mm/decade, significance shaded)
# Middle: Gulf of Guinea SST vs rainfall correlation map
# Right: SPEI-3 time series at four named points
# Plus console printout of key summary statistics.

import os, sys, json
sys.path.insert(0, '/home/ubuntu/west-africa-climate/src')
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy import stats

import wac_config as C
import wac_plot as P
import wac_stats as S

YEARS = np.arange(2000, 2026, dtype=float)

# ---------- panel A: rainfall trend ----------
ds_r = xr.open_dataset(os.path.join(C.RAW, 'chirps_westafrica_monthly.nc'))
p = ds_r['precip']
# keep one float32 copy in memory only; annual trend and anomalies share it
parr = np.asarray(p, dtype=np.float32)
annual = np.nansum(parr.reshape(26, 12, parr.shape[1], parr.shape[2]), axis=1)
# trend_per_cell expects time on the LAST axis
annual_t = np.transpose(annual, (1, 2, 0))
slope_yr_t, pval_t, r2 = S.trend_per_cell(YEARS, annual_t)
slope_dec = S.trend_per_decade(slope_yr_t)
pval = pval_t
land = np.isfinite(parr).sum(axis=0) > 12
region_mean = np.nanmean(annual, axis=(1, 2))
del annual, annual_t, slope_yr_t, r2
# parr is reused in place as the detrended anomaly field (panel B)
sig = (pval < 0.05) & land & np.isfinite(slope_dec)

# ---------- panel B: SST-rainfall correlation ----------
sst_path = os.path.join(C.RAW, 'oisst_monmean_full.nc')
if not os.path.exists(sst_path):
    sst_path = '/tmp/oisst_monmean.nc'
if not os.path.exists(sst_path):
    sst_path = '/tmp/oisst_monmean_full.nc'
ds_sst = xr.open_dataset(sst_path)
lon = np.asarray(ds_sst.lon.values)
if (lon > 180).any():
    ds_sst = ds_sst.assign_coords(lon=np.where(lon > 180, lon - 360, lon))
    ds_sst = ds_sst.sortby('lon').sortby('lat')
ds_sst = ds_sst.sel(lon=slice(-40, 40), lat=slice(-10, 25),
                    time=slice('2000-01-01', '2025-12-31'))
sst_arr = np.asarray(ds_sst['sst'], dtype=np.float32)
sst_t = pd.DatetimeIndex(ds_sst.time.values)
p_t = pd.DatetimeIndex(p.time.values)
plat = np.asarray(p.lat.values); plon = np.asarray(p.lon.values)
common = pd.DatetimeIndex(sorted(set(sst_t) & set(p_t)))
si = sst_t.get_indexer(common)
sst_a = sst_arr[si]; del sst_arr
# p and the study-area CHIRPS array share the same aligned time axis, so
# reuse the float32 array in place (no second 543 MB copy)
p_a = parr
def anom_detrend(a):
    """Climatological anomaly (grand climatology) with per-cell linear
    detrend. Memory-safe: full-size temporaries avoided via per-year loops."""
    n, m = a.shape[0], 12
    ny = n // m
    clim = np.nanmean(a.reshape(ny, m, *a.shape[1:]), axis=0)  # (12, ...)
    clim_rep = np.tile(clim, (ny, 1, 1))
    a -= clim_rep  # climatological anomalies, in place
    del clim_rep
    ty = np.arange(n, dtype=float)
    ty_c = ty - ty.mean()
    scale = (ty_c ** 2).sum()
    trend = np.nansum(a * ty_c.reshape(-1, *([1] * (a.ndim - 1))), axis=0) / scale
    # intercept + trend removal, per-year to avoid a full-size temporary
    tyb = ty_c.reshape(-1, *([1] * (a.ndim - 1)))
    for y in range(ny):
        b = a[y * m:(y + 1) * m]
        ic = np.nanmean(b - trend * tyb[y * m:(y + 1) * m], axis=0)
        b -= trend * tyb[y * m:(y + 1) * m]
        b -= ic
    return a
sst_d = anom_detrend(sst_a); p_d = anom_detrend(p_a)
_lon, _lat = np.meshgrid(np.asarray(ds_sst.lon.values),
                           np.asarray(ds_sst.lat.values))
gog_mask = ((_lon >= -10) & (_lon <= 10) & (_lat >= -5) & (_lat <= 6))
gog_mean = np.nanmean(sst_d[:, gog_mask], axis=1)
# vectorized correlation (same approach as Notebook 03)
valid = np.isfinite(p_d)
gm = gog_mean - np.nanmean(gog_mean)
gd = gog_mean.copy()
pd2 = np.where(valid, p_d, np.nan) - np.nanmean(np.where(valid, p_d, np.nan), axis=0)
num = np.nansum(pd2 * gd.reshape(-1, 1, 1), axis=0)
den = np.sqrt(np.nansum(pd2 ** 2, axis=0)) * np.sqrt((gd ** 2).sum())
rho = np.where(den > 0, num / den, np.nan)
n_common = np.isfinite(gog_mean).sum()
se = np.sqrt((1 - rho ** 2) / (n_common - 2))
tv = np.abs(rho) / np.where(se > 0, se, np.inf)
from scipy.stats import t as tdist
pv2 = 2 * tdist.sf(tv, n_common - 2)
sig2 = (pv2 < 0.05) & np.isfinite(rho) & valid.all(axis=0)

# ---------- panel C: SPEI series ----------
pet_path = os.path.join(C.PROC, 'pet_thornthwaite_mm.npy')
have_pet = os.path.exists(pet_path)
spei3 = {}
for name, (plon2, plat2, zone) in C.POINTS.items():
    path = os.path.join(C.PROC, f'spei3_{name}.npy')
    spei3[name] = np.load(path) if os.path.exists(path) else None
if list(spei3.values())[0] is None:
    print('warning: SPEI arrays not cached; panel C omitted in this run')

# ---------- figure ----------
fig = plt.figure(figsize=(15, 4.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.32)

ax1 = fig.add_subplot(gs[0], projection=P.ccrs.PlateCarree())
ax1.set_extent(C.study_extent())
ax1.add_feature(P.cfeature.LAND.with_scale('110m'), facecolor='#e8e4d9', zorder=0)
ax1.add_feature(P.cfeature.OCEAN.with_scale('110m'), facecolor='#b8d4e3', zorder=0)
ax1.add_feature(P.cfeature.COASTLINE.with_scale('110m'), linewidth=0.6, zorder=3)
ax1.add_feature(P.cfeature.BORDERS.with_scale('110m'), linewidth=0.4, linestyle=':',
                color='k', alpha=0.5, zorder=3)
gl = ax1.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4, zorder=2)
gl.top_labels = False; gl.right_labels = False
im1 = ax1.pcolormesh(plon, plat, np.ma.masked_invalid(slope_dec), cmap='RdBu_r',
                     vmin=-400, vmax=400, transform=P.ccrs.PlateCarree(), zorder=2)
sigm = np.ma.masked_where(~sig, sig.astype(float))
ax1.contourf(plon, plat, sigm, levels=[0.5, 1.5], hatches=['..'], colors='none',
             transform=P.ccrs.PlateCarree(), zorder=4)
cb1 = fig.colorbar(im1, ax=ax1, shrink=0.8, pad=0.05)
cb1.set_label('mm decade$^{-1}$')
ax1.set_title('(a) Annual rainfall trend, 2000–2025')

ax2 = fig.add_subplot(gs[1], projection=P.ccrs.PlateCarree())
ax2.set_extent([-40, 40, -10, 25])
ax2.add_feature(P.cfeature.LAND.with_scale('110m'), facecolor='#e8e4d9', zorder=0)
ax2.add_feature(P.cfeature.OCEAN.with_scale('110m'), facecolor='#b8d4e3', zorder=0)
ax2.add_feature(P.cfeature.COASTLINE.with_scale('110m'), linewidth=0.6, zorder=3)
gl = ax2.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4, zorder=2)
gl.top_labels = False; gl.right_labels = False
im2 = ax2.pcolormesh(plon, plat, np.ma.masked_invalid(rho), cmap='RdBu_r',
                     vmin=-0.6, vmax=0.6, transform=P.ccrs.PlateCarree(), zorder=2)
sig2m = np.ma.masked_where(~sig2, sig2.astype(float))
ax2.contourf(plon, plat, sig2m, levels=[0.5, 1.5], hatches=['..'], colors='none',
             transform=P.ccrs.PlateCarree(), zorder=4)
cb2 = fig.colorbar(im2, ax=ax2, shrink=0.8, pad=0.05)
cb2.set_label('Pearson r')
ax2.set_title('(b) GoG SST vs detrended rainfall, 2000–2025')

if list(spei3.values())[0] is not None:
    ax3 = fig.add_subplot(gs[2])
    ptimes = pd.DatetimeIndex(p.time.values)
    cols = {'Lagos': '#1f77b4', 'Akure': '#2ca02c', 'Kano': '#d62728', 'Bamako': '#9467bd'}
    for name, s in spei3.items():
        ax3.plot(ptimes, s, linewidth=0.8, label=name, color=cols[name])
    ax3.axhspan(-1, 1, color='#aaaaaa', alpha=0.15)
    ax3.axhline(0, color='k', linewidth=0.6)
    ax3.set_ylabel('SPEI-3')
    ax3.set_title('(c) SPEI-3 at four locations')
    ax3.legend(fontsize=8, ncol=4, loc='lower left')
    ax3.grid(alpha=0.3, linewidth=0.4)
    ax3.set_xlim(ptimes[0], ptimes[-1])

fig.suptitle('West Africa coupled ocean–atmosphere climate variability, 2000–2025',
             fontsize=13, y=1.02)
fig.savefig(os.path.join(C.FIG, 'synthesis_panel.png'), dpi=300,
            bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved synthesis_panel.png')

# ---------- console summary ----------
b, a, r, pv, se = stats.linregress(YEARS, region_mean)
print('\n================== CONSOLE SUMMARY ==================')
print(f'Region-mean annual rainfall trend: {b*120:+.1f} mm/decade (R²={r*r:.2f}, p={pv:.3f})')
print(f'GoG SST-rainfall correlation: max {np.nanmax(rho):+.2f}, min {np.nanmin(rho):+.2f}')
print(f'Significant trend grid fraction: {sig.sum()/land.sum()*100:.1f}%')
onset = pd.read_csv(os.path.join(C.PROC, 'onset_cessation_dates.csv'))
for city in ['Lagos', 'Akure']:
    onset_doy = pd.to_datetime(onset[f'{city.lower()}_onset'].replace('', np.nan)).dt.dayofyear
    ok = onset_doy.notna()
    if ok.sum() >= 8:
        b2, a2, r2v, pv2v, _ = stats.linregress(onset_doy[ok].index.values, onset_doy[ok].values)
        print(f'{city} onset trend: {b2*10:+.1f} DOY/decade (p={pv2v:.3f})')
if os.path.exists(os.path.join(C.PROC, 'spei3_Lagos.npy')):
    driest_year = YEARS[np.argmin([np.nanmin(spei3[n][pd.DatetimeIndex(p.time.values).year.values == y])
                                   for y in range(2000, 2026)])] if False else None
    # simpler: driest SPEI-3 value overall
    allmin = {n: float(np.nanmin(s)) for n, s in spei3.items()}
    print(f'Driest SPEI-3 values: {allmin}')
print('======================================================')
