# Notebook 04: Drought and wet extremes — SPI and SPEI
# Precipitation: CHIRPS v2.0 monthly. Temperature for PET: CRU TS 4.08 tmp
# (Thornthwaite PET). If CRU temperature is unavailable, SPEI falls back to
# SPI (rainfall-only) and is labeled as SPI throughout.
#
# Standardization follows Vicente-Serrano et al. (2010, Hydrol. Earth Syst.
# Sci. 14: 301-321): 3-parameter log-logistic fit to the (P-PET) series,
# then inverse-normal transform. PET: Thornthwaite (1948), which needs only
# monthly mean temperature and latitude.

import os, sys
sys.path.insert(0, '/home/ubuntu/west-africa-climate/src')
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy import stats, optimize
from scipy.special import ndtri

import wac_config as C
import wac_plot as P

POINTS = C.POINTS
YEARS = list(range(2000, 2026))

# ----------------------------------------------------------------------
# 1. Rainfall from CHIRPS (monthly, study area)
# ----------------------------------------------------------------------
ds_r = xr.open_dataset(os.path.join(C.RAW, 'chirps_westafrica_monthly.nc'))
p = ds_r['precip']
ptimes = pd.DatetimeIndex(p.time.values)
plat = np.asarray(p.lat.values); plon = np.asarray(p.lon.values)
# point extraction helpers (lazy, no full in-memory copy)
def point_series(lonv, latv):
    yi = int(np.argmin(np.abs(latv - plat))); xi = int(np.argmin(np.abs(lonv - plon)))
    return np.asarray(p.isel(lon=xi, lat=yi), dtype=float)

# ----------------------------------------------------------------------
# 2. PET from CRU TS 4.08 temperature (Thornthwaite)
# ----------------------------------------------------------------------
def daylength_hours(lat, month):
    """Mean daylight hours for month m at latitude lat (Thornthwaite 1948 table
    approximation via solar geometry)."""
    latr = np.deg2rad(lat)
    dec = -23.45 * np.cos(np.deg2rad(360 / 365 * (pd.Timestamp(2000, 1, 15).replace(month=month)
                                                  - pd.Timestamp(2000, 1, 1)).days + 10))
    decr = np.deg2rad(dec)
    ha = np.arccos(-np.tan(latr) * np.tan(decr))
    return np.clip(24 * ha / np.pi, 0, 24)

def thornthwaite_pet(monthly_t, lat):
    """Thornthwaite (1948) monthly PET (mm/month). monthly_t: (..., 12) monthly
    means; lat may be scalar or (...) array matching leading dims. Returns
    (..., 12) PET."""
    t = np.asarray(monthly_t, dtype=float)
    warm = np.where(t > 0)
    x = np.full_like(t, np.nan)
    if np.ndim(t) == 1:
        if (t > 0).any():
            xi = t > 0
            i_annual = np.nansum(np.maximum(t / 5, 0) ** 1.514)
            a = (6.75e-7 * i_annual ** 3 - 7.71e-5 * i_annual ** 2
                 + 1.792e-2 * i_annual + 0.4924)
            for m in range(12):
                if t[m] > 0:
                    x[m] = 16 * daylength_hours(lat, m + 1) / 12 \
                           * (10 * t[m] / i_annual) ** a
                elif t[m] < 0:
                    x[m] = 0.0
    else:
        i_annual = np.nansum(np.maximum(t / 5, 0) ** 1.514, axis=0)  # (lat, lon)
        a = (6.75e-7 * i_annual[None, ...] ** 3 - 7.71e-5 * i_annual[None, ...] ** 2
             + 1.792e-2 * i_annual[None, ...] + 0.4924)  # (1, lat, lon)
        dl = np.stack([daylength_hours(lat, m + 1) for m in range(12)],
                      axis=-1)  # (lat, 12)
        with np.errstate(invalid='ignore', divide='ignore'):
            x = np.where(t > 0,
                         16 * dl.T[..., None] / 12 *
                         (10 * t / np.maximum(i_annual[None, ...], 1e-9)) ** a,
                         np.where(t < 0, 0.0, np.nan))
    return x

cru_path = os.path.join(C.RAW, 'cru_tmp_subset.nc')
have_cru_tmp = os.path.exists(cru_path)
if have_cru_tmp:
    try:
        ds_t = xr.open_dataset(cru_path)
        ttimes = pd.DatetimeIndex(ds_t.time.values)
        print('CRU TMP subset loaded:', ds_t['tmp'].sizes)
    except Exception as e:
        print('CRU TMP load failed:', e); have_cru_tmp = False
else:
    print('CRU tmp file not present — will use SPI (rainfall-only)')

if not have_cru_tmp:
    PET_PATH = None
else:
    # monthly PET grid for 2000-2023 using 2000-2023 mean monthly T per cell
    tlon = np.asarray(ds_t.lon.values); tlat = np.asarray(ds_t.lat.values)
    t_arr = np.asarray(ds_t['tmp'], dtype=float)  # (time, lat_c, lon_c) — subset is 4 MB
    tclim = np.nanmean(t_arr.reshape(-1, 12, *t_arr.shape[1:]), axis=0)  # (12, lat_c, lon_c)
    del t_arr
    # align to CHIRPS grid (nearest), vectorized
    plon_i = np.array([int(np.argmin(np.abs(tlon - clo))) for clo in plon])
    plat_i = np.array([int(np.argmin(np.abs(tlat - cla))) for cla in plat])
    t_on_p = tclim[np.ix_(np.arange(12), plat_i)][:, :, plon_i]  # (12, lat_p, lon_p)
    del tclim
    # lat must be 1-D (shape (lat,)) so daylength stacks to (lat, 12);
    # passing (lat, 1) over-transposes the output to (12, 12, lat, lon)
    pet_grid = thornthwaite_pet(t_on_p, plat)
    np.save(os.path.join(C.PROC, 'pet_thornthwaite_mm.npy'), pet_grid)
    print('PET grid saved (Thornthwaite, CRU TS 4.08 climatology)')

# ----------------------------------------------------------------------
# 3. Log-logistic fit and standardized index (SPI/SPEI)
# ----------------------------------------------------------------------
def fit_loglogistic(x):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    def negll(params):
        a, b, g = params
        if a <= 0 or b <= 0:
            return 1e12
        try:
            y = ((x - g) / a) ** b
            ll = (np.log(b) - np.log(a) + (b - 1) * np.log(y)
                  - (1 + b) * np.log1p(y)).sum()
            return -ll
        except Exception:
            return 1e12
    x0 = np.nanpercentile(x, [50, 50, 5]); x0[2] = 0.0
    try:
        res = optimize.minimize(negll, x0, method='Nelder-Mead',
                                options={'maxiter': 5000})
        a, b, g = res.x
        if a <= 0 or b <= 0:
            raise ValueError
    except Exception:
        a, b, g = np.nanstd(x), 2.0, np.nanmedian(x)
    return a, b, g

def standardized_index(d, scale):
    """d: 1-D monthly series (P or P-PET). Returns index at each month for the
    given accumulation scale (months)."""
    n = len(d)
    out = np.full(n, np.nan)
    for k in range(scale - 1, n):
        seg = d[k - scale + 1:k + 1]
        if np.isnan(seg).any():
            continue
        a, b, g = fit_loglogistic(seg)
        try:
            prob = 1 - 1 / (1 + ((seg[-1] - g) / a) ** b)
            prob = np.clip(prob, 1e-6, 1 - 1e-6)  # avoid ndtri overflow
            out[k] = ndtri(prob)
        except Exception:
            out[k] = np.nan
    return out

# ----------------------------------------------------------------------
# 4. Compute at the 4 points and zones
# ----------------------------------------------------------------------
SCALE = 3
MODE = 'SPEI' if have_cru_tmp else 'SPI'
print(f'\nComputing {MODE}-{SCALE} at {len(POINTS)} points...')

results = {}
rain_series = {}  # raw monthly rainfall at each point (312,)
pet_grid = np.load(os.path.join(C.PROC, 'pet_thornthwaite_mm.npy')) if have_cru_tmp else None

def point_pet(plon2, plat2):
    """PET monthly series (312,) at a point: PET is 12-month climatology,
    tiled. pet_grid is interpolated onto the CHIRPS grid."""
    yi = int(np.argmin(np.abs(plat2 - plat))); xi = int(np.argmin(np.abs(plon2 - plon)))
    return np.tile(pet_grid[:, yi, xi], 26)

for name, (plon2, plat2, zone) in POINTS.items():
    yi = int(np.argmin(np.abs(plat2 - plat))); xi = int(np.argmin(np.abs(plon2 - plon)))
    rain = point_series(plon2, plat2)
    if np.isnan(rain).all():
        # coastal CHIRPS cells can be ocean-masked; search outward to the
        # nearest valid land cell (radius 3 grid points ~ 15 km)
        found = False
        for r2 in range(1, 4):
            for dy in range(-r2, r2 + 1):
                for dx in range(-r2, r2 + 1):
                    yy, xx = yi + dy, xi + dx
                    if 0 <= yy < len(plat) and 0 <= xx < len(plon):
                        cand = np.asarray(p.isel(lon=xx, lat=yy), dtype=float)
                        if not np.isnan(cand).all():
                            rain, found = cand, True
                            break
                if found:
                    break
            if found:
                break
        if not found:
            print(f'{name}: no valid CHIRPS cell nearby, skipping')
            continue
        print(f'{name}: nearest-cell used at ({plat[yy]:.2f}N, {plon[xx]:.2f}E)')
    rain_series[name] = rain
    if have_cru_tmp and pet_grid is not None:
        diff = rain - point_pet(plon2, plat2)
    else:
        diff = rain
    idx = standardized_index(diff, SCALE)
    ok = np.isfinite(idx)
    ndx = np.where(ok)[0]
    if len(ndx) == 0:
        print(f'{name}: {MODE}-{SCALE} could not be computed '
              '(all-NaN index, likely masked coast), skipping')
        continue
    results[name] = idx
    print(f'{name:8s} ({zone:18s}): min {MODE}-{SCALE} = {np.nanmin(idx):.2f} '
          f'({ptimes[ndx[np.argmin(idx[ndx])]].strftime("%b %Y")}), '
          f'wettest = {np.nanmax(idx):+.2f}')

# drought episodes: 12-month index as well for severity/duration
print('\n=== drought episodes (SPEI-12 <= -1, consecutive months) ===')
spei12_all = {}
for name, (plon2, plat2, zone) in POINTS.items():
    if name not in results:
        continue
    rain2 = rain_series[name]
    if have_cru_tmp and pet_grid is not None:
        diff = rain2 - point_pet(plon2, plat2)
    else:
        diff = rain2
    idx12 = standardized_index(diff, 12)
    spei12_all[name] = idx12
    # episode detection
    wet = idx12 <= -1.0
    starts, ends, dur, sev = [], [], [], []
    in_ep = False
    for k in range(len(idx12)):
        if wet[k] and not in_ep:
            s0 = k; in_ep = True
        elif not wet[k] and in_ep:
            starts.append(s0); ends.append(k - 1); in_ep = False
    if in_ep:
        starts.append(s0); ends.append(len(idx12) - 1)
    print(f'{name:8s}: {len(starts)} drought episodes (SPEI-12 <= -1.0):',
          [(ptimes[s].strftime('%b %Y'), ptimes[e].strftime('%b %Y'), e - s + 1)
           for s, e in zip(starts[:5], ends[:5])])

# ----------------------------------------------------------------------
# 5. Drought frequency per decade
# ----------------------------------------------------------------------
decades = {2000: (2000, 2009), 2010: (2010, 2019), 2020: (2020, 2025)}
fig, ax = plt.subplots(figsize=(7.5, 4.5))
names = list(POINTS)
x = np.arange(len(names)); w = 0.26
for di, (dec, (y0, y1)) in enumerate(decades.items()):
    counts = []
    for name, (plon2, plat2, zone) in POINTS.items():
        yi = np.argmin(np.abs(plat2 - plat)); xi = np.argmin(np.abs(plon2 - plon))
        idx12 = spei12_all[name]
        window = (ptimes.year >= y0) & (ptimes.year <= y1)
        wet = (idx12 <= -1.0) & window
        # count distinct episodes in window
        n_ep = 0; in_ep = False
        for k in range(len(idx12)):
            if wet[k] and not in_ep:
                n_ep += 1; in_ep = True
            elif not wet[k]:
                in_ep = False
        counts.append(n_ep)
    ax.bar(x + (di - 1) * w, counts, width=w,
           label=f'{y0}s{"–25" if y0 == 2020 else ""}', color=['#1f77b4', '#ff7f0e', '#2ca02c'][di])
ax.set_xticks(x); ax.set_xticklabels(names)
ax.set_ylabel('Drought episodes (SPEI-12 ≤ −1.0)')
ax.set_title(f'Drought frequency by decade ({MODE} framework, Thornthwaite PET)')
ax.legend(fontsize=9)
ax.grid(alpha=0.3, linewidth=0.4, axis='y')
fig.tight_layout()
fig.savefig(os.path.join(C.FIG, 'drought_frequency.png'),
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved drought_frequency.png')

# ----------------------------------------------------------------------
# 6. SPEI time series figure
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.5))
colors = {'Lagos': '#1f77b4', 'Akure': '#2ca02c', 'Kano': '#d62728', 'Bamako': '#9467bd'}
for name, idx in results.items():
    ax.plot(ptimes, idx, linewidth=0.8, label=f'{name} ({MODE}-{SCALE})',
            color=colors[name])
ax.axhspan(-1, 1, color='#aaaaaa', alpha=0.15)
ax.axhline(0, color='k', linewidth=0.6)
for thr, lab in [(-1, 'moderate drought (−1)'), (-1.5, 'severe (−1.5)'),
                 (-2, 'extreme (−2)')]:
    ax.axhline(thr, color='#d62728', linewidth=0.5, linestyle=':', alpha=0.7)
ax.set_ylabel(f'{MODE}-{SCALE} (standard deviations)')
ax.set_title(f'{MODE}-{SCALE} at four West African locations, 2000–2025')
ax.legend(fontsize=8, ncol=4, loc='lower left')
ax.grid(alpha=0.3, linewidth=0.4)
fig.tight_layout()
fig.savefig(os.path.join(C.FIG, 'spei_timeseries.png'),
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved spei_timeseries.png')

# ----------------------------------------------------------------------
# 7. Save annual minima per zone to CSV
# ----------------------------------------------------------------------
rows = []
for name, idx in results.items():
    for y in YEARS:
        w = ptimes.year == y
        rows.append(dict(point=name, year=y,
                         spei3_annual_min=float(np.nanmin(idx[w]))))
pd.DataFrame(rows).to_csv(os.path.join(C.PROC, 'spei_annual_min.csv'), index=False)
print('saved spei_annual_min.csv')
# ----------------------------------------------------------------------
# 8. Cache SPEI-3 arrays for Notebook 05 synthesis panel
# ----------------------------------------------------------------------
for name, idx in results.items():
    np.save(os.path.join(C.PROC, f'spei3_{name}.npy'), np.asarray(idx, dtype=np.float32))
print('cached spei3_*.npy for Notebook 05')
print(f'\nMODE used: {MODE} ({"CRU TS 4.08 Thornthwaite PET" if have_cru_tmp else "SPI fallback"})')
