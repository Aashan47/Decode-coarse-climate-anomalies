
import os, yaml
import numpy as np
from src.geoembed_downscaler.utils.metrics import rmse, mae, pearsonr
from src.geoembed_downscaler.data.embeddings import load_embeddings
from src.geoembed_downscaler.data.coarse import load_coarse_month, resample_to_fine
from src.geoembed_downscaler.data.stations import idw_rasterize
import torch
from src.geoembed_downscaler.models.mlp import MLPDecoder

def main():
    cfg = yaml.safe_load(open("configs/example_mlp_temp.yaml"))
    fine_profile = np.load(os.path.join(cfg["data_root"], "geo_profile.npy"), allow_pickle=True).item()

    # load model
    state = torch.load(os.path.join(cfg["run_dir"], "best.pt"), map_location="cpu")
    # infer input dim from embeddings + coarse + static synthesis
    E, _ = load_embeddings(os.path.join(cfg["data_root"], "embeddings", f"E_{cfg['val_months'][0]}.npy"))
    H,W,D = E.shape
    # rough static count guess from config
    sdim = len(cfg.get("include_static", []))
    in_dim = D + 1 + sdim
    model = MLPDecoder(in_dim=in_dim, hidden=cfg["hidden_size"], dropout=cfg["dropout"])
    model.load_state_dict(state)
    model.eval()

    # evaluate on test months
    nc_path = os.path.join(cfg["data_root"], "coarse", "coarse_anom_2022.nc")
    stations_csv = os.path.join(cfg["data_root"], "stations", "stations_2022.csv")

    for m in cfg["test_months"]:
        E, _ = load_embeddings(os.path.join(cfg["data_root"], "embeddings", f"E_{m}.npy"))
        coarse, cprof = load_coarse_month(nc_path, "anom", m)
        coarse_up = resample_to_fine(coarse, cprof, (H,W), fine_profile, method=cfg["coarse_sampling"])
        tgt, mask = idw_rasterize(stations_csv, m, fine_profile)
        # synth static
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
        Xz = (X - mu)/sd
        with torch.no_grad():
            pred = model(torch.from_numpy(Xz[mask]).float()).numpy()
        y = tgt[mask]
        print(f"Month {m}  RMSE {rmse(y,pred):.4f}  MAE {mae(y,pred):.4f}  r {pearsonr(y,pred):.3f}")

if __name__ == "__main__":
    main()
