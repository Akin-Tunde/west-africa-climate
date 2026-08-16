"""Patch NB03: replace detrend_inplace with a memory-safe yearly-loop version
that never allocates a full (312, 440, 800) temporary."""
import re

path = 'notebooks/03_sst_rainfall_linkage.py'
src = open(path).read()

new_func = '''def detrend_inplace(a):
    """Memory-safe detrended climatological anomaly (in place).
    Operates year by year so no full-array temporaries are allocated."""
    n, m = a.shape[0], 12
    ny = n // m
    clim = np.nanmean(a.reshape(ny, m, *a.shape[1:]), axis=1)  # (ny, ...)
    ty_c = np.arange(n, dtype=float) - (n - 1) / 2.0
    scale = (ty_c ** 2).sum()
    # detrended anomalies without allocating a full (n,...) array
    # trend per cell via yearly blocks
    trend = np.zeros(a.shape[1:], dtype=np.float64)
    for y in range(ny):
        block = a[y * m:(y + 1) * m]          # (12, ...)
        block -= np.repeat(clim[y:y + 1], m, axis=0)
        trend += np.nansum(block * ty_c[y * m:(y + 1) * m]
                           .reshape(-1, *([1] * (block.ndim - 1))), axis=0)
        a[y * m:(y + 1) * m] = block
    trend /= scale
    intercept = np.zeros(a.shape[1:], dtype=np.float64)
    for y in range(ny):
        block = a[y * m:(y + 1) * m]
        block -= trend * ty_c[y * m:(y + 1) * m].reshape(
            -1, *([1] * (block.ndim - 1)))
        intercept += np.nansum(block, axis=0)
        a[y * m:(y + 1) * m] = block
    intercept /= n
    for y in range(ny):
        a[y * m:(y + 1) * m] -= intercept
    return a
'''

src = re.sub(
    r'def detrend_inplace\(a\):.*?return a\n',
    new_func, src, count=1, flags=re.S)

open(path, 'w').write(src)
print('patched')
