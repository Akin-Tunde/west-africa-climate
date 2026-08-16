"""Patch NB03 detrend_inplace: correct in-place detrended climatological
anomaly. Previous version subtracted the trend TWICE (once in the trend
accumulation loop, again in the intercept loop)."""
import re

path = 'notebooks/03_sst_rainfall_linkage.py'
src = open(path).read()

new_func = '''def detrend_inplace(a):
    """Memory-safe detrended climatological anomaly (in place).
    Removes the 12-month climatology and a per-cell linear trend.
    Never allocates a full (n, ...) temporary."""
    n, m = a.shape[0], 12
    ny = n // m
    clim = np.nanmean(a.reshape(ny, m, *a.shape[1:]), axis=1)  # (ny, ...)
    ty_c = np.arange(n, dtype=float) - (n - 1) / 2.0
    scale = (ty_c ** 2).sum()
    # step 1: subtract the annual climatology, year by year
    for y in range(ny):
        block = a[y * m:(y + 1) * m]
        block -= np.repeat(clim[y:y + 1], m, axis=0)
        a[y * m:(y + 1) * m] = block
    # step 2: per-cell linear trend from the climatology-free series
    trend = np.zeros(a.shape[1:], dtype=np.float64)
    for y in range(ny):
        trend += np.nansum(
            a[y * m:(y + 1) * m] *
            ty_c[y * m:(y + 1) * m].reshape(-1, *([1] * (a.ndim - 1))),
            axis=0)
    trend /= scale
    # step 3: intercept (mean of trend-free series) and full removal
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
'''

src = re.sub(r'def detrend_inplace\(a\):.*?return a\n', new_func, src,
             count=1, flags=re.S)

open(path, 'w').write(src)
print('patched v2')
