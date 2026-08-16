"""Debug standardized_index from NB04."""
import numpy as np
import xarray as xr
import sys
sys.path.insert(0, '/home/ubuntu/west-africa-climate/src')

p = xr.open_dataset('data/raw/chirps_westafrica_monthly.nc')
plat = np.asarray(p.lat.values); plon = np.asarray(p.lon.values)
# Kano 12.0N 8.52E
i = int(np.argmin(np.abs(plat - 12.0))); j = int(np.argmin(np.abs(plon - 8.52)))
rr = np.asarray(p['precip'][:, i, j], dtype=float)
print('Kano rain: nan', np.isnan(rr).sum(), 'mean %.1f' % np.nanmean(rr))

# replicate NB04 functions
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
    from scipy import optimize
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
    n = len(d)
    out = np.full(n, np.nan)
    from scipy.special import ndtri
    for k in range(scale - 1, n):
        seg = d[k - scale + 1:k + 1]
        if np.isnan(seg).any():
            continue
        a, b, g = fit_loglogistic(seg)
        try:
            prob = 1 - 1 / (1 + ((seg[-1] - g) / a) ** b)
            out[k] = ndtri(prob)
        except Exception:
            out[k] = np.nan
    return out

idx3 = standardized_index(rr, 3)
print('SPI-3: nanfrac %.2f' % np.isnan(idx3).mean())
idx12 = standardized_index(rr, 12)
print('SPI-12: nanfrac %.2f' % np.isnan(idx12).mean())
# single fit test
seg = rr[100:103]
a, b, g = fit_loglogistic(seg)
print('fit test on seg:', a, b, g)
seg2 = rr[0:120]
a2, b2, g2 = fit_loglogistic(seg2)
print('fit test on longer seg:', a2, b2, g2)
y = ((seg2[-1] - g2) / a2) ** b2
print('prob =', 1 - 1 / (1 + y))
