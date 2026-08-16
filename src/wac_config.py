"""Common constants and helpers for the west-africa-climate analyses.

Study area and zone definitions, named points, and plotting style shared by
all notebooks.
"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "data", "raw")
PROC = os.path.join(BASE, "data", "processed")
FIG = os.path.join(BASE, "figures")

# Study area
LON_MIN, LON_MAX = -20.0, 20.0
LAT_MIN, LAT_MAX = 0.0, 22.0

# Analysis zones (latitude bands)
ZONES = {
    "Coastal (0-6N)": (0.0, 6.0),
    "Forest (6-10N)": (6.0, 10.0),
    "Sahel (10-20N)": (10.0, 20.0),
}

# Named analysis points: (name, lon, lat, zone)
POINTS = {
    "Lagos": (3.39, 6.45, "Coastal (0-6N)"),
    "Akure": (5.20, 7.25, "Forest (6-10N)"),
    "Kano": (8.52, 12.00, "Sahel (10-20N)"),
    "Bamako": (-8.00, 12.65, "Sahel (10-20N)"),
}

PERIOD = (2000, 2025)

# Plotting style: perceptually uniform, jet-free
import matplotlib as mpl
mpl.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": False,
    "font.size": 10,
    "axes.titlesize": 11,
})
try:
    import cartopy.crs as ccrs
    STUDY_CRS = ccrs.PlateCarree()
except ImportError:
    ccrs = None
    STUDY_CRS = None

def study_extent():
    return [LON_MIN, LON_MAX, LAT_MIN, LAT_MAX]
