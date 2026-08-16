"""Fix the climatology bug in NB03 and NB05: use GRAND monthly climatology
(12 values), not per-year means.

NB03: anom_detrend and detrend_inplace currently do
    clim = nanmean(a.reshape(ny, 12, ...), axis=1)   -> (ny, ...) PER YEAR  [BUG]
Should be
    clim = nanmean(a.reshape(ny, 12, ...), axis=0)   -> (12, ...) GRAND
and then a -= tile(clim, (ny, 1, 1)).

NB05: anom_detrend does nanmean(..., axis=1) -> (ny, ...) per year [BUG]
Fix identically.

Both are patched in place via regex."""
import re

def fix_nb(path, func_name, nyear_arg):
    src = open(path).read()
    if func_name == 'anom_detrend':
        old = re.search(r'def anom_detrend\(a\):.*?return anom - trend .*?\n',
                        src, flags=re.S)
        new = '''def anom_detrend(a):
    """Climatological anomaly (grand climatology) with per-cell linear
    detrend. Memory-safe: works in place on the copy passed in."""
    n, m = a.shape[0], 12
    ny = n // m
    clim = np.nanmean(a.reshape(ny, m, *a.shape[1:]), axis=0)  # (12, ...)
    a -= np.tile(clim, (ny, 1, 1))
    ty = np.arange(n, dtype=float)
    ty_c = ty - ty.mean()
    scale = (ty_c ** 2).sum()
    trend = np.nansum(a * ty_c.reshape(-1, *([1] * (a.ndim - 1))), axis=0) / scale
    intercept = np.nanmean(a - trend * ty.reshape(-1, *([1] * (a.ndim - 1))),
                           axis=0)
    a -= trend * ty.reshape(-1, *([1] * (a.ndim - 1)))
    a -= intercept
    return a
'''
        src = re.sub(r'def anom_detrend\(a\):.*?return anom - trend .*?\n',
                     new, src, count=1, flags=re.S)
    else:
        old = re.search(r'def detrend_inplace\(a\):.*?return a\n',
                        src, flags=re.S)
        new = '''def detrend_inplace(a):
    """Grand-climatology anomaly + per-cell linear detrend, memory-safe."""
    n, m = a.shape[0], 12
    ny = n // m
    clim = np.nanmean(a.reshape(ny, m, *a.shape[1:]), axis=0)  # (12, ...)
    a -= np.tile(clim, (ny, 1, 1))
    ty = np.arange(n, dtype=float)
    ty_c = ty - ty.mean()
    scale = (ty_c ** 2).sum()
    trend = np.zeros(a.shape[1:], dtype=np.float64)
    for y in range(ny):
        trend += np.nansum(
            a[y * m:(y + 1) * m] *
            ty_c[y * m:(y + 1) * m].reshape(-1, *([1] * (a.ndim - 1))),
            axis=0)
    trend /= scale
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
        src = re.sub(r'def detrend_inplace\(a\):.*?return a\n',
                     new, src, count=1, flags=re.S)
    open(path, 'w').write(src)
    print(f'{path}: {func_name} fixed')

fix_nb('notebooks/03_sst_rainfall_linkage.py', 'anom_detrend', None)
fix_nb('notebooks/03_sst_rainfall_linkage.py', 'detrend_inplace', None)
fix_nb('notebooks/05_synthesis_maps.py', 'anom_detrend', None)
