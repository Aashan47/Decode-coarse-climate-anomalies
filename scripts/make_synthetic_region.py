
import os, argparse, numpy as np
import rasterio as rio
from rasterio.transform import from_origin
import xarray as xr
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--H", type=int, default=512)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--embed_dim", type=int, default=64)
    args = ap.parse_args()

    root = args.out
    os.makedirs(root, exist_ok=True)
    for d in ["embeddings","coarse","stations","static","targets_10m","splits"]:
        os.makedirs(os.path.join(root, d), exist_ok=True)

    # Geo profile (arbitrary UTM‑like)
    res = 10.0
    transform = from_origin(500000.0, 3000000.0, res, res)
    profile = {"crs": "EPSG:32633", "transform": transform, "height": args.H, "width": args.W}
    np.save(os.path.join(root, "geo_profile.npy"), profile, allow_pickle=True)

    # Embeddings per month
    rng = np.random.default_rng(0)
    months = ["2022-09","2022-10","2022-11","2022-12"]
    base = rng.normal(0, 1, size=(args.H, args.W, args.embed_dim)).astype(np.float32)
    for m in months:
        drift = (months.index(m)+1) * 0.05
        E = base + rng.normal(0, 0.1, size=base.shape).astype(np.float32) + drift
        np.save(os.path.join(root, "embeddings", f"E_{m}.npy"), E)

    # Coarse anomaly NC (4x4 grid monthly means)
    lat = np.linspace(30, 31, 4)
    lon = np.linspace(70, 71, 4)
    t = np.array([np.datetime64(m) for m in months])
    anom = np.zeros((4, len(lat), len(lon)), np.float32)
    for i, m in enumerate(months):
        anom[i] = np.sin(i/4.0*np.pi)*0.5 + rng.normal(0, 0.05, size=(len(lat),len(lon)))
    ds = xr.Dataset({"anom": (("time","lat","lon"), anom)}, coords={"time": t, "lat": lat, "lon": lon})
    ds.to_netcdf(os.path.join(root, "coarse", "coarse_anom_2022.nc"))

    # Stations time series (5 stations)
    st = []
    for sid in range(5):
        slat = 30.2 + 0.6*rng.random()
        slon = 70.2 + 0.6*rng.random()
        for m in months:
            val = float(np.sin(months.index(m)/4.0*np.pi)*0.5 + rng.normal(0, 0.1))
            st.append({"station_id": sid, "time": f"{m}-15", "lat": slat, "lon": slon, "value": val})
    pd.DataFrame(st).to_csv(os.path.join(root, "stations", "stations_2022.csv"), index=False)

    print("Synthetic region built at", root)

if __name__ == "__main__":
    main()
