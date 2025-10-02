
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.transform import rowcol
from pyproj import Transformer

def idw_rasterize(stations_csv, month_str, fine_profile, power=2.0, radius_px=100):
    """
    Build a 10 m target raster from station anomalies (already anomaly vs regional mean).
    CSV columns: station_id, time, lat, lon, value
    Returns (H,W) float32 and a boolean mask for pixels with support.
    """
    df = pd.read_csv(stations_csv, parse_dates=["time"])
    df = df[df["time"].dt.strftime("%Y-%m") == month_str]
    H = fine_profile["height"]; W = fine_profile["width"]
    out = np.zeros((H,W), dtype=np.float32)
    wsum = np.zeros((H,W), dtype=np.float32)
    mask = np.zeros((H,W), dtype=bool)

    crs = fine_profile["crs"]
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    with rio.Env():
        for _, r in df.iterrows():
            x, y = transformer.transform(r["lon"], r["lat"])
            rr, cc = rowcol(fine_profile["transform"], x, y)
            # Neighborhood window
            r0 = max(0, rr - radius_px); r1 = min(H, rr + radius_px + 1)
            c0 = max(0, cc - radius_px); c1 = min(W, cc + radius_px + 1)
            yy, xx = np.ogrid[r0:r1, c0:c1]
            dy = yy - rr; dx = xx - cc
            dist2 = dx*dx + dy*dy
            dist2[dist2 == 0] = 1.0
            w = 1.0 / (dist2 ** (power/2.0))
            out[r0:r1, c0:c1] += w * float(r["value"])
            wsum[r0:r1, c0:c1] += w
            mask[r0:r1, c0:c1] = True

    out[wsum > 0] /= wsum[wsum > 0]
    return out, mask
