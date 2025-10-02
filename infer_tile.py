
import os, yaml
import numpy as np
import torch
from src.geoembed_downscaler.utils.tiling import gen_tiles, stitch
from src.geoembed_downscaler.data.embeddings import load_embeddings
from src.geoembed_downscaler.data.coarse import load_coarse_month, resample_to_fine
import rasterio as rio

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/example_mlp_temp.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--month", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    os.makedirs(args.out, exist_ok=True)

    fine_profile = np.load(os.path.join(cfg["data_root"], "geo_profile.npy"), allow_pickle=True).item()
    E, prof = load_embeddings(os.path.join(cfg["data_root"], "embeddings", f"E_{args.month}.npy"))
    H,W,D = E.shape
    nc_path = os.path.join(cfg["data_root"], "coarse", "coarse_anom_2022.nc")
    coarse, cprof = load_coarse_month(nc_path, "anom", args.month)
    coarse_up = resample_to_fine(coarse, cprof, (H,W), fine_profile, method=cfg["coarse_sampling"])

    sdim = len(cfg.get("include_static", []))
    in_dim = D + 1 + sdim
    from src.geoembed_downscaler.models.mlp import MLPDecoder
    model = MLPDecoder(in_dim=in_dim, hidden=cfg["hidden_size"], dropout=cfg["dropout"])
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.eval()

    yy, xx = np.mgrid[0:H,0:W]
    S = []
    if "dem" in cfg.get("include_static", []): S.append((yy.astype(np.float32))/H * 100.0)
    if "slope" in cfg.get("include_static", []): S.append(np.abs(np.gradient(yy.astype(np.float32), axis=0)))
    if "aspect" in cfg.get("include_static", []): S.append(np.mod(np.arctan2(yy-yy.mean(), xx-xx.mean()), 2*np.pi).astype(np.float32))
    if len(S)>0:
        S = np.stack(S, axis=-1)
        X = np.concatenate([E, coarse_up[...,None], S], axis=-1)
    else:
        X = np.concatenate([E, coarse_up[...,None]], axis=-1)

    mu = X.mean(axis=(0,1), keepdims=True); sd = X.std(axis=(0,1), keepdims=True) + 1e-6

    tile = cfg["tile_size"]; ov = cfg["tile_overlap"]
    out = np.zeros((H,W), np.float32)
    cnt = np.zeros((H,W), np.float32)
    for y, x in gen_tiles(H, W, tile, ov):
        patch = X[y:y+tile, x:x+tile]
        z = (patch - mu)/sd
        with torch.no_grad():
            pred = model(torch.from_numpy(z.reshape(-1, z.shape[-1])).float()).numpy()
        pred = pred.reshape(patch.shape[0], patch.shape[1])
        out, cnt = stitch(out, cnt, y, x, pred, ov)
    out[cnt>0] /= cnt[cnt>0]

    # write GeoTIFF
    profile = dict(
        driver="GTiff",
        dtype="float32",
        height=H,
        width=W,
        count=1,
        crs=fine_profile["crs"],
        transform=fine_profile["transform"]
    )
    ofn = os.path.join(args.out, f"downscaled_{args.month}.tif")
    with rio.open(ofn, "w", **profile) as ds:
        ds.write(out, 1)
    print("Wrote", ofn)

if __name__ == "__main__":
    main()
