"""Re-test method A with the v2 detrend logic against method B."""
import numpy as np
import xarray as xr
from scipy import stats

p = xr.open_dataset('/home/ubuntu/west-africa-climate/data/raw/chirps_westafrica_monthly.nc')
rr = np.asarray(p['precip'][:, 145, 234].values, dtype=np.float64)
m, ny, n = 12, 26, 312
ty_c = np.arange(n, dtype=float) - (n - 1) / 2.0
sc = (ty_c ** 2).sum()

def detrend_a(a):
    clim = np.nanmean(a.reshape(ny, m), axis=1)
    for y in range(ny):
        b = a[y*m:(y+1)*m]; b -= np.repeat(clim[y:y+1], m); a[y*m:(y+1)*m] = b
    trend = 0.0
    for y in range(ny):
        trend += np.nansum(a[y*m:(y+1)*m] * ty_c[y*m:(y+1)*m])
    trend /= sc
    intercept = 0.0
    for y in range(ny):
        intercept += np.nansum(a[y*m:(y+1)*m] - trend * ty_c[y*m:(y+1)*m])
    intercept /= n
    for y in range(ny):
        b = a[y*m:(y+1)*m]
        b -= trend * ty_c[y*m:(y+1)*m]
        b -= intercept
        a[y*m:(y+1)*m] = b
    return a

def detrend_b(a):
    c = np.nanmean(a.reshape(ny, m), axis=0)
    a = a - np.tile(c, ny)
    lr = stats.linregress(np.arange(n), a)
    return a - (lr.slope * np.arange(n) + lr.intercept)

a = detrend_a(rr.copy())
b = detrend_b(rr.copy())
print('A annual means:', np.round(a.reshape(ny, m).mean(axis=1)[:6], 3))
print('B annual means:', np.round(b.reshape(ny, m).mean(axis=1)[:6], 3))
print('A mean: %.2e, B mean: %.2e' % (a.mean(), b.mean()))
print('corr(A,B): %.4f' % np.corrcoef(a, b)[0, 1])
