"""Shared publication-quality figure helpers.

All figures: 300 dpi, labeled axes with units, colorbars, coastlines and
graticule (via cartopy natural_earth), perceptually uniform colormaps.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False


def regional_ax(proj=None, fig=None):
    """Return a cartopy axes limited to the West Africa study region."""
    if proj is None:
        proj = ccrs.PlateCarree()
    if fig is None:
        fig = plt.gcf()
    ax = fig.add_subplot(111, projection=proj)
    ax.set_extent([-20, 20, 0, 22], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#e8e4d9",
                   edgecolor="none", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#b8d4e3",
                   zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.6,
                   zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.4,
                   linestyle=":", color="k", alpha=0.5, zorder=3)
    gl = ax.gridlines(draw_labels=False, linewidth=0.3, alpha=0.4, zorder=2)
    gl.top_labels = False
    gl.right_labels = False
    return ax


def plot_field_map(lon, lat, field, cmap="viridis", title="", units="",
                   vmin=None, vmax=None, cbar_label=None, sig=None,
                   sig_label="p<0.05", figsize=(6.2, 5.5)):
    """Pcolormesh of a 2D field over the study region with optional
    significance stippling (sig: boolean array, True = significant)."""
    if sig is not None and sig.shape != field.shape:
        sig = None
    fig = plt.figure(figsize=figsize)
    ax = regional_ax()
    lon = np.atleast_1d(np.asarray(lon))
    lat = np.atleast_1d(np.asarray(lat))
    kwargs = dict(vmin=vmin, vmax=vmax, cmap=cmap, transform=ccrs.PlateCarree(),
                  zorder=2)
    im = ax.pcolormesh(lon, lat, np.ma.masked_invalid(field), **kwargs)
    if sig is not None:
        sig = np.ma.masked_where(~sig, sig)
        ax.contourf(lon, lat, sig.astype(float), levels=[0.5, 1.5],
                    hatches=[".."], colors="none",
                    transform=ccrs.PlateCarree(), zorder=4)
        from matplotlib.lines import Line2D
        ax.text(0.02, 0.03, sig_label, transform=ax.transAxes, fontsize=8,
                va="bottom", bbox=dict(facecolor="white", alpha=0.7,
                                       edgecolor="none"))
    cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.04)
    cb.set_label(cbar_label or (units if units else ""))
    ax.set_title(title, fontsize=11)
    return fig, ax, im


def plot_timeseries_panel(dates, series_dict, ylabel, title, figsize=(9, 4.5)):
    fig, ax = plt.subplots(figsize=figsize)
    for label, s in series_dict.items():
        s = np.asarray(s, dtype=float)
        ax.plot(dates, s, linewidth=1.0, label=label)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=9, ncol=min(len(series_dict), 4), loc="upper left")
    ax.set_xlim(dates[0], dates[-1])
    ax.grid(alpha=0.3, linewidth=0.4)
    return fig, ax


CMAP_DIVERGE = "RdBu_r"
CMAP_SEQUENTIAL = "viridis"
CMAP_DROUGHT = "RdYlGn"
