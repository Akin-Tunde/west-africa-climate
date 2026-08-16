"""Verify the CRU tmp subset window before NB04 runs."""
import xarray as xr

ds = xr.open_dataset('/home/ubuntu/west-africa-climate/data/raw/cru_tmp_subset.nc')
print(ds)
t = ds.time.values
print('time:', t[0], '->', t[-1], '| count:', len(t))
lat = ds.lat.values
print('lat:', lat.min(), '->', lat.max(), '| n:', len(lat))
lon = ds.lon.values
print('lon:', lon.min(), '->', lon.max(), '| n:', len(lon))
v = ds['tmp']
print('tmp stats:', float(v.min()), float(v.max()))
assert lat[0] < lat[-1], 'lat must be ascending'
