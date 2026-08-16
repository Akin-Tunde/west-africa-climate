# Notebook 02: Monsoon onset and cessation (CHIRPS monthly 0.05, threshold method)
# Points: Lagos, Akure. Method: a monthly-resolution analogue of the
# Laux et al. (2008, Agric. For. Meteorol. 148: 698-712) 20/45 rule, applied
# to CHIRPS monthly accumulations (daily files are ~1.1 GB per year globally,
# so this analysis uses the monthly product for reproducibility on modest
# hardware; see README section 4 for the honest-resolution caveat).
#
# Definition used (precise):
#   onset_month  = first calendar month (Feb-Jul) with >= 20 mm rainfall AND
#                  the two following months accumulating >= 45 mm in total
#   (monthly analogue of the "20/45 rule"; onset DOY reported as the middle
#    day of the onset month, ~15th)
#   cessation_month: last calendar month (Sep-Dec) with >= 1 mm rainfall
#   (simple robust working definition, stated honestly in the README)
# Temporal resolution: monthly CHIRPS (calendar months).

import os, sys, datetime
sys.path.insert(0, '/home/ubuntu/west-africa-climate/src')
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy import stats

import wac_config as C
import wac_plot as P

POINTS = {'Lagos': (3.39, 6.45), 'Akure': (5.20, 7.25)}
YEARS = range(2000, 2026)
ONSET_MM = 20.0
FOLLOW_MM = 45.0

# ----------------------------------------------------------------------
# 1. Load CHIRPS monthly 0.05 for the region
# ----------------------------------------------------------------------
raw = os.path.join(C.RAW, 'chirps_westafrica_monthly.nc')
ds = xr.open_dataset(raw)
p = ds['precip']
times = pd.DatetimeIndex(p.time.values)
parr = np.asarray(p, dtype=float)  # (time, lat, lon)
lat = np.asarray(p.lat.values); lon = np.asarray(p.lon.values)
print('CHIRPS monthly loaded:', dict(time=len(times), lat=len(lat), lon=len(lon)))

# ----------------------------------------------------------------------
# 2. Monthly onset/cessation detection
# ----------------------------------------------------------------------
def to_df(ts, start_idx):
    """Return DataFrame (year x month) from flat monthly series."""
    n = len(ts)
    years = times[start_idx:start_idx + n].year.values
    months = times[start_idx:start_idx + n].month.values
    m = pd.DataFrame(ts, index=pd.MultiIndex.from_arrays([years, months]),
                     columns=['rain'])
    return m.unstack()['rain']

pt_results = {}
onset_dates, cessation_dates = {}, {}

for name, (plon, plat) in POINTS.items():
    yi = np.argmin(np.abs(plat - lat)); xi = np.argmin(np.abs(plon - lon))
    ann = parr.reshape(26, 12, parr.shape[1], parr.shape[2])[:, :, yi, xi].sum(axis=1)
    print(f'{name}: cell ({lat[yi]:.2f}N, {lon[xi]:.2f}E), mean annual {ann.mean():.0f} mm')
    m = to_df(parr[:, yi, xi], 0)  # (2000..2025 x 1..12)

    onsets, cessations = [], []
    for y in YEARS:
        if y not in m.index:
            onsets.append(pd.NaT); cessations.append(pd.NaT)
            continue
        row = m.loc[y]
        # onset: first month Feb(2)..Jul(7) with >=20mm and next 2 months >=45mm
        onset_found = None
        for mo in range(2, 8):
            nxt = mo + 1, mo + 2
            if all(k in row.index for k in nxt):
                if row[mo] >= ONSET_MM and (row[nxt[0]] + row[nxt[1]]) >= FOLLOW_MM:
                    onset_found = mo
                    break
        if onset_found is not None:
            onsets.append(pd.Timestamp(y, onset_found, 15))
        else:
            onsets.append(pd.NaT)
        # cessation: last month Sep(9)..Dec(12) with >=100 mm
        # (1 mm keeps capturing December drizzle and makes cessation
        #  degenerate at month 12 everywhere; 100 mm marks the end of the
        #  substantial rainy season — see README section 4)
        late = [mo for mo in range(9, 13) if mo in row.index and row[mo] >= 100.0]
        if late:
            cessations.append(pd.Timestamp(y, late[-1], 15))
        else:
            cessations.append(pd.NaT)

    on_s = pd.Series(onsets, index=list(YEARS), name='onset')
    ce_s = pd.Series(cessations, index=list(YEARS), name='cessation')
    onset_dates[name] = on_s; cessation_dates[name] = ce_s

    doy = on_s.apply(lambda d: d.dayofyear if pd.notna(d) else np.nan)
    ok = doy.notna()
    if ok.sum() >= 8:
        b, a, r, pv, se = stats.linregress(doy[ok].index.values, doy[ok].values)
        pt_results[name] = dict(onset_trend_doy_per_dec=b * 10, r2=r * r, p=pv)
        print(f"{name}: onset trend {b*10:+.1f} DOY/decade (R²={r*r:.2f}, p={pv:.3f}), "
              f"mean onset DOY {doy.mean():.0f} (≈ {datetime.date(2000,1,1)+datetime.timedelta(int(doy.mean())-1)})")

    # rainfall amount vs onset timing
    on_doy = doy[ok].values
    tot = np.array([m.loc[y].sum() for y in doy[ok].index])
    r, pv = stats.pearsonr(on_doy, tot)
    rs, pvs = stats.spearmanr(on_doy, tot)
    pt_results[name]['r_amount_onset'] = r
    pt_results[name]['p_amount_onset'] = pv
    print(f"{name}: rainfall-total vs onset-DOY Pearson r={r:.2f} (p={pv:.3f}), "
          f"Spearman rho={rs:.2f} (p={pvs:.3f})")

# ----------------------------------------------------------------------
# 3. Figure: onset/cessation time series
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
colors = {'Lagos': '#1f77b4', 'Akure': '#2ca02c'}
for ax, field, title in zip(axes, [onset_dates, cessation_dates],
                            ['Monsoon onset (Lagos, Akure)', 'Monsoon cessation (Lagos, Akure)']):
    for name, s in field.items():
        doy = s.apply(lambda d: d.dayofyear if pd.notna(d) else np.nan)
        ax.plot(list(YEARS), doy.values, 'o-', color=colors[name],
                linewidth=1.2, markersize=4, label=name)
        ok = doy.notna()
        if ok.sum() >= 8:
            b, a, *_ = stats.linregress(doy[ok].index.values, doy[ok].values)
            ax.plot(list(YEARS), a + b * np.array(list(YEARS)), '--',
                    color=colors[name], linewidth=0.9,
                    label=f'{name} trend ({b*10:+.1f}/decade)')
    ax.set_xlabel('Year'); ax.set_ylabel('Day of year (mid-month)')
    ax.set_title(title); ax.legend(fontsize=8)
    ax.grid(alpha=0.3, linewidth=0.4)
    if 'onset' in title:
        ax.set_ylim(ax.get_ylim()[::-1])
fig.tight_layout()
fig.savefig(os.path.join(C.FIG, 'onset_timeseries.png'),
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('saved onset_timeseries.png')

# ----------------------------------------------------------------------
# 4. Save onset/cessation dates to CSV
# ----------------------------------------------------------------------
df = pd.DataFrame({
    'year': list(YEARS),
    'lagos_onset': [str(x.date()) if pd.notna(x) else '' for x in onset_dates['Lagos']],
    'lagos_cessation': [str(x.date()) if pd.notna(x) else '' for x in cessation_dates['Lagos']],
    'akure_onset': [str(x.date()) if pd.notna(x) else '' for x in onset_dates['Akure']],
    'akure_cessation': [str(x.date()) if pd.notna(x) else '' for x in cessation_dates['Akure']],
})
df.to_csv(os.path.join(C.PROC, 'onset_cessation_dates.csv'), index=False)
pd.DataFrame(pt_results).to_csv(os.path.join(C.PROC, 'summary_onset.csv'))
print('saved onset_cessation_dates.csv, summary_onset.csv')
