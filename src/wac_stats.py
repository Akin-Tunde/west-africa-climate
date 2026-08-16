"""Shared statistical utilities: trends, anomalies, standardization.

All methods are standard and documented:
- OLS linear trend + two-sided t-test per grid cell (for trend maps)
- Spearman rank correlation as a robustness check where noted
- detrended monthly anomalies for teleconnection analysis
"""
import numpy as np
from scipy import stats


def trend_per_cell(x, y):
    """OLS slope (units of y per unit x) and p-value of slope != 0.

    x: 1-D array (e.g. years), y: [..., len(x)] masked array of time series.
    Returns (slope, intercept, t_pvalue, r_squared) with same leading shape
    as y. Non-finite or all-NaN series -> NaN outputs.
    """
    y = np.ma.masked_invalid(y)
    x = np.asarray(x, dtype=float)
    n = y.shape[-1]
    xm = x - x.mean()
    sxx = (xm * xm).sum()
    shape = y.shape[:-1]
    slope = np.full(shape, np.nan)
    pval = np.full(shape, np.nan)
    r2 = np.full(shape, np.nan)
    for idx in np.ndindex(*shape):
        ys = y[idx].compressed()
        if ys.size < 3:
            continue
        xs = x[: ys.size] if ys.size < n else x
        b, a, r, pv, _ = stats.linregress(xs, ys)
        slope[idx] = b
        pval[idx] = pv
        r2[idx] = r * r
    return slope, pval, r2


def trend_per_decade(slope_monthly):
    """Convert a per-month trend to per-decade: slope * 120."""
    return slope_monthly * 120.0


def anomalies(series, clim_window=None):
    """Monthly anomalies: value minus climatology (30-year default)."""
    s = np.asarray(series, dtype=float)
    if clim_window is None:
        clim_window = min(len(s), 30)
    clim = np.nanmean(s[:clim_window].reshape(-1, 12), axis=0)
    return s - np.tile(clim, len(s) // 12 + 1)[: s.shape[0]]


def detrend(series):
    """Remove linear trend from a 1-D series, preserving NaN structure."""
    s = np.asarray(series, dtype=float)
    good = ~np.isnan(s)
    if good.sum() < 3:
        return s.copy()
    idx = np.arange(len(s))
    b, a, *_ = stats.linregress(idx[good], s[good])
    return s - (a + b * idx)


def zscore(series):
    s = np.asarray(series, dtype=float)
    m, sd = np.nanmean(s), np.nanstd(s, ddof=1)
    return (s - m) / sd if sd > 0 else np.zeros_like(s)


def pearson_r(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 10:
        return np.nan, np.nan
    r, p = stats.pearsonr(a[mask], b[mask])
    return r, p


def spearman_r(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 10:
        return np.nan, np.nan
    r, p = stats.spearmanr(a[mask], b[mask])
    return r, p
