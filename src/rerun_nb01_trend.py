"""Rerun only the trend-map portion of NB01 (the fix) to avoid the full
439 MB load cycle, by reading NB01's own outputs where possible and
recomputing the trend field from CHIRPS directly."""
import os
import sys
sys.path.insert(0, '/home/ubuntu/west-africa-climate/src')
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import t as tdist
import wac_config as C
import wac_plot as P

ds = xr.open_dataset(os.path.join(C.RAW, 'chirps_westafrica_monthly.nc'))
p = ds['precip']
tyears = np.arange(2000, 2026, dtype=float)
parr2 = np.asarray(ds['precip'])
annual = np.nansum(parr2.reshape(26, 12, parr2.shape[1], parr2.shape[2]), axis=1)
del parr2
n, h, w = annual.shape
X = np.vstack([np.ones(n), tyears]).T
A = np.linalg.lstsq(X, annual.reshape(n, h * w), rcond=None)[0]
slope_yr = A[1].reshape(h, w)
resid = annual.reshape(n, h * w) - X @ A
mse = (resid ** 2).sum(axis=0) / (n - 2)
se = np.sqrt(mse / ((tyears - tyears.mean()) ** 2).sum()).reshape(h, w)
tstat = np.abs(slope_yr) / np.where(se > 0, se, np.inf)
pval = 2 * tdist.sf(tstat, n - 2)
slope_dec = slope_yr * 120.0
clim_annual = annual.mean(axis=0)
slope_pct = slope_dec / np.maximum(clim_annual, 50.0) * 100.0
land = np.isfinite(annual).sum(axis=0) > 0
mask_arid = clim_annual < 100.0
sig = (pval < 0.05) & np.isfinite(slope_pct) & ~mask_arid
field = np.where(mask_arid, np.nan, slope_pct)

fig, ax, im = P.plot_field_map(
    np.asarray(p.lon.values), np.asarray(p.lat.values), field,
    cmap='RdBu_r', vmin=-40, vmax=40, units='%/decade',
    title='Annual rainfall trend, 2000–2025\n(% decade$^{-1}$ of 2000–2025 mean)',
    sig=sig, sig_label='significant (p < 0.05)')
fig.savefig(os.path.join(C.FIG, 'rainfall_trend_map.png'),
            dpi=300, bbox_inches='tight', facecolor='white')
import matplotlib.pyplot as plt
plt.close(fig)
print('saved rainfall_trend_map.png')
