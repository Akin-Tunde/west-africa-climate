"""Why do method A (NB03 yearly-loop in-place) and method B differ?"""
import numpy as np
import xarray as xr
from scipy import stats

p = xr.open_dataset('/home/ubuntu/west-africa-climate/data/raw/chirps_westafrica_monthly.nc')
rr = np.asarray(p['precip'][:, 145, 234].values, dtype=np.float64)
m, ny, n = 12, 26, 312
ty_c = np.arange(n, dtype=float) - (n - 1) / 2.0
sc = (ty_c ** 2).sum()

# Method A
a = rr.copy()
clim = np.nanmean(a.reshape(ny, m), axis=1)
print('clim per year: mean %.1f, std %.1f, yr0 %.1f yr25 %.1f' %
      (clim.mean(), clim.std(), clim[0].mean(), clim[25].mean()))
for y in range(ny):
    b = a[y * m:(y + 1) * m]
    b -= np.repeat(clim[y:y + 1], m, axis=0)
    a[y * m:(y + 1) * m] = b
print('after clim subtract: year means:', [a[y*m:(y+1)*m].mean() for y in range(3)])
tr = 0.0
for y in range(ny):
    b = a[y * m:(y + 1) * m]
    tr += np.nansum(b * ty_c[y * m:(y + 1) * m])
tr /= sc
print('trend A: %.3f' % tr)
ic = 0.0
for y in range(ny):
    b = a[y * m:(y + 1) * m]
    b -= tr * ty_c[y * m:(y + 1) * m]
    ic += np.nansum(b)
    a[y * m:(y + 1) * m] = b
ic /= n
print('intercept A: %.3f' % ic)
a -= ic

# Method B
c = np.nanmean(rr.reshape(ny, m), axis=0)
b2 = rr - np.tile(c, ny)
lr = stats.linregress(np.arange(n), b2)
print('trend B: %.3f, intercept B: %.3f' % (lr.slope, lr.intercept))
b2 = b2 - (lr.slope * np.arange(n) + lr.intercept)

print('\ncorr(A,B): %.4f' % np.corrcoef(a, b2)[0, 1])
print('A-B max abs diff: %.3f' % np.abs(a - b2).max())
# print first few values
print('\nA[:6]:', np.round(a[:6], 2))
print('B[:6]:', np.round(b2[:6], 2))
# annual means of A and B
print('\nA annual means:', np.round(a.reshape(ny, m).mean(axis=1)[:6], 2))
print('B annual means:', np.round(b2.reshape(ny, m).mean(axis=1)[:6], 2))
