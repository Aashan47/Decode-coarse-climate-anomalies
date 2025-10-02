
import numpy as np
import xarray as xr
import rasterio as rio
from rasterio.warp import reproject, Resampling

def load_coarse_month(nc_path, var, month_str):
    ds = xr.open_dataset(nc_path)
    # Expect ds[var](time, lat, lon). Select month by string prefix (YYYY-MM)
    sel = ds.sel(time=ds.time.dt.strftime("%Y-%m") == month_str)
    arr = np.asarray(sel[var].mean(dim="time"))  # (lat, lon) monthly mean anomaly
    # Geo info from ds
    # Build a raster profile-like dict
    lats = np.asarray(sel["lat"] if "lat" in sel else sel["latitude"])
    lons = np.asarray(sel["lon"] if "lon" in sel else sel["longitude"])
    # Assume regular grid, north-up
    res_lat = abs(lats[1]-lats[0])
    res_lon = abs(lons[1]-lons[0])
    transform = rio.transform.from_origin(lons.min(), lats.max(), res_lon, res_lat)
    profile = {"crs": "EPSG:4326", "transform": transform, "height": arr.shape[0], "width": arr.shape[1]}
    return arr.astype(np.float32), profile

def resample_to_fine(coarse_arr, coarse_profile, fine_shape, fine_profile, method="bilinear"):
    resampling = Resampling.bilinear if method == "bilinear" else Resampling.nearest
    out = np.zeros(fine_shape, dtype=np.float32)
    reproject(
        source=coarse_arr,
        destination=out,
        src_transform=coarse_profile["transform"],
        src_crs=coarse_profile["crs"],
        dst_transform=fine_profile["transform"],
        dst_crs=fine_profile["crs"],
        resampling=resampling
    )
    return out
