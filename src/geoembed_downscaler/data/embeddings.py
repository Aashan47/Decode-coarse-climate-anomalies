
import os, json
import numpy as np
import rasterio as rio

def load_embeddings(path):
    """
    Load 10 m embeddings for a month. Supports .tif (C,H,W) or .npy (H,W,D).
    Returns (arr, profile) where arr is (H,W,D) float32 and profile has CRS, transform.
    """
    if path.endswith(".npy"):
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 3 and arr.shape[0] != arr.shape[-1]:  # assume (H,W,D)
            pass
        if os.path.exists(path + ".json"):
            meta = json.load(open(path + ".json"))
            profile = {"crs": meta.get("crs"), "transform": meta.get("transform")}
        else:
            profile = {}
        return arr, profile
    else:
        with rio.open(path) as ds:
            data = ds.read()  # (C,H,W) or (H,W)
            if data.ndim == 3:
                data = np.moveaxis(data, 0, -1)  # (H,W,C)
            else:
                data = data[..., None]
            data = data.astype(np.float32)
            profile = ds.profile
            return data, profile
