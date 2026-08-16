# Notebook 06 (bonus): Atmospheric circulation — African Easterly Jet signal
# NCEP Reanalysis I monthly 850/600 hPa winds and SLP, 2000-2024.
# Note: NCEP R1 is a coarse (2.5°) older reanalysis; we use it as an
# illustration only, and label the source edition honestly.

import os, sys
sys.path.insert(0, '/home/ubuntu/west-africa-climate/src')
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

import wac_config as C
import wac_plot as P

# ----------------------------------------------------------------------
# 1. Load NCEP monthly means
# ----------------------------------------------------------------------
# Pre-subsetted West Africa files (2000-2025, 0-22.5N, -22-22E) built by
# src/download_ncep.py to keep memory use low in the sandbox.
U_PATH = os.path.join(C.RAW, 'ncep_u850_wide_2000_2025.nc')
V_PATH = os.path.join(C.RAW, 'ncep_v850_wide_2000_2025.nc')
SLP_PATH = os.path.join(C.RAW, 'ncep_slp_wide_2000_2025.nc')
u8 = xr.open_dataset(U_PATH).rename({'u_wind': 'uwnd'})
v8 = xr.open_dataset(V_PATH).rename({'v_wind': 'vwnd'})
slp = xr.open_dataset(SLP_PATH).rename({'slp': 'slp'})
times = pd.DatetimeIndex(u8.time.values)
u8 = u8.sel(time=slice('2000-01-01', '2025-12-31'))
v8 = v8.sel(time=slice('2000-01-01', '2025-12-31'))
slp = slp.sel(time=slice('2000-01-01', '2025-12-31'))
times = times[(times >= '2000-01-01') & (times <= '2025-12-31')]

# ----------------------------------------------------------------------
# 2. Summer (JAS) climatology of 850 hPa winds — AEJ signature (easterlies
#    maximum between 10-20N)
# ----------------------------------------------------------------------
sum_u = np.nanmean(np.asarray(u8['uwnd'])[times.month.isin([7, 8, 9])], axis=0)
sum_v = np.nanmean(np.asarray(v8['vwnd'])[times.month.isin([7, 8, 9])], axis=0)
sum_slp = np.nanmean(np.asarray(slp['slp'])[times.month.isin([7, 8, 9])], axis=0)
lon = np.asarray(u8.lon.values); lat = np.asarray(u8.lat.values)

fig = plt.figure(figsize=(8.5, 5.5))
ax = fig.add_subplot(111, projection=P.ccrs.PlateCarree())
ax.set_extent([-30, 40, 0, 22])
ax.add_feature(P.cfeature.LAND.with_scale('110m'), facecolor='#e8e4d9', zorder=0)
ax.add_feature(P.cfeature.OCEAN.with_scale('110m'), facecolor='#b8d4e3', zorder=0)
ax.add_feature(P.cfeature.COASTLINE.with_scale('110m'), linewidth=0.6, zorder=3)
gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4, zorder=2)
gl.top_labels = False; gl.right_labels = False
im = ax.pcolormesh(lon, lat, sum_u, cmap='RdBu_r', vmin=-12, vmax=12,
                   transform=P.ccrs.PlateCarree(), zorder=2)
ax.contour(lon, lat, sum_slp / 100, levels=np.arange(1000, 1022, 2),
           colors='k', linewidths=0.6, transform=P.ccrs.PlateCarree(), zorder=3)
# wind vectors (subsample)
step = 2
X, Y = np.meshgrid(lon, lat)
Q = ax.quiver(X[::step, ::step], Y[::step, ::step],
              sum_u[::step, ::step], sum_v[::step, ::step],
              transform=P.ccrs.PlateCarree(), zorder=4,
              color='navy', scale=120, width=0.0035)
cb = fig.colorbar(im, ax=ax, shrink=0.75)
cb.set_label('850 hPa zonal wind (m s$^{-1}$)')
ax.set_title('JAS mean 850 hPa wind climatology, 2000–2025 (NCEP R1)\n'
             'vectors: wind; contours: SLP (hPa). Negative (blue) zonal wind = easterlies — AEJ core between 10–20°N.',
             fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(C.FIG, 'aej_summer_wind_climatology.png'),
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved aej_summer_wind_climatology.png')

# AEJ latitude profile: print location of easterly maximum at 10°E
prof = sum_u[:, np.argmin(np.abs(lon - 10))]
jmax = np.argmin(prof)
print(f'AEJ easterly max at 10°E: {lat[jmax]:.0f}°N, {prof[jmax]:.1f} m/s '
      f'(JAS mean, NCEP R1 2000–2025)')

# ----------------------------------------------------------------------
# 3. Save summary
# ----------------------------------------------------------------------
import json
with open(os.path.join(C.PROC, 'summary_circulation.json'), 'w') as f:
    json.dump({'aej_lat_10E': float(lat[jmax]),
               'aej_speed_ms': float(prof[jmax])}, f, indent=2)
