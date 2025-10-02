
import os, yaml, math
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from src.geoembed_downscaler.data.embeddings import load_embeddings
from src.geoembed_downscaler.data.coarse import load_coarse_month, resample_to_fine
from src.geoembed_downscaler.data.stations import idw_rasterize
from src.geoembed_downscaler.models.mlp import MLPDecoder
from src.geoembed_downscaler.models.ridge import RidgeDecoder

class PixelDataset(Dataset):
    def __init__(self, cfg, months, nc_path, stations_csv, embed_pattern, fine_profile, static_arrs):
        self.X = []
        self.y = []
        for m in months:
            E, _ = load_embeddings(embed_pattern.format(m=m))
            H, W, D = E.shape
            coarse, cprof = load_coarse_month(nc_path, var="anom", month_str=m)
            coarse_up = resample_to_fine(coarse, cprof, (H,W), fine_profile, method=cfg["coarse_sampling"])
            tgt, mask = idw_rasterize(stations_csv, m, fine_profile)
            if static_arrs is not None and len(static_arrs) > 0:
                S = np.concatenate([a[...,None] if a.ndim==2 else a for a in static_arrs], axis=-1)
                feats = np.concatenate([E, coarse_up[...,None], S], axis=-1)
            else:
                feats = np.concatenate([E, coarse_up[...,None]], axis=-1)
            # z-score embeddings per month
            mu = feats.mean(axis=(0,1), keepdims=True)
            sd = feats.std(axis=(0,1), keepdims=True) + 1e-6
            feats = (feats - mu) / sd

            self.X.append(feats[mask])
            self.y.append(tgt[mask])
        self.X = np.concatenate(self.X, axis=0).astype(np.float32)
        self.y = np.concatenate(self.y, axis=0).astype(np.float32)

    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i): return self.X[i], self.y[i]

def maybe_static(cfg, fine_profile, H, W):
    # For demo we synthesize simple static channels if requested
    S = []
    inc = cfg.get("include_static", [])
    yy, xx = np.mgrid[0:H, 0:W]
    if "dem" in inc:
        S.append((yy.astype(np.float32))/H * 100.0)
    if "slope" in inc:
        S.append(np.abs(np.gradient(yy.astype(np.float32), axis=0)))
    if "aspect" in inc:
        S.append(np.mod(np.arctan2(yy-yy.mean(), xx-xx.mean()), 2*np.pi).astype(np.float32))
    return S

def main():
    cfg = yaml.safe_load(open("configs/example_mlp_temp.yaml"))
    os.makedirs(cfg["run_dir"], exist_ok=True)

    # Synthetic paths
    nc_path = os.path.join(cfg["data_root"], "coarse", "coarse_anom_2022.nc")
    stations_csv = os.path.join(cfg["data_root"], "stations", "stations_2022.csv")
    embed_pattern = os.path.join(cfg["data_root"], "embeddings", "E_{m}.npy")
    # Geo profile from template
    fine_profile = np.load(os.path.join(cfg["data_root"], "geo_profile.npy"), allow_pickle=True).item()
    H, W = fine_profile["height"], fine_profile["width"]

    # Static features (demo)
    S = maybe_static(cfg, fine_profile, H, W)

    train_ds = PixelDataset(cfg, cfg["train_months"], nc_path, stations_csv, embed_pattern, fine_profile, S)
    val_ds   = PixelDataset(cfg, cfg["val_months"],   nc_path, stations_csv, embed_pattern, fine_profile, S)

    if cfg["model"] == "ridge":
        model = RidgeDecoder(alpha=1.0)
        model.fit(train_ds.X, train_ds.y)
        preds = model.predict(val_ds.X)
        rmse = float(np.sqrt(np.mean((preds - val_ds.y)**2)))
        print("Val RMSE:", rmse)
        np.save(os.path.join(cfg["run_dir"], "ridge_coef.npy"), model.model.coef_)
        return

    # torch MLP
    model = MLPDecoder(in_dim=train_ds.X.shape[1], hidden=cfg["hidden_size"], dropout=cfg["dropout"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best_rmse = 1e9
    patience = 0

    def loop(ds, train=True):
        loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=train, num_workers=0)
        total, se = 0, 0.0
        if train: model.train()
        else: model.eval()
        for X, y in loader:
            X = X.to(device); y = y.to(device)
            if train:
                opt.zero_grad()
                pred = model(X)
                loss = torch.mean((pred - y)**2)
                loss.backward()
                opt.step()
            else:
                with torch.no_grad():
                    pred = model(X)
                loss = torch.mean((pred - y)**2)
            n = y.numel()
            total += n
            se += float(loss) * n
        return math.sqrt(se/total)

    for epoch in range(cfg["epochs"]):
        tr = loop(train_ds, True)
        va = loop(val_ds, False)
        print(f"Epoch {epoch+1}: train RMSE {tr:.4f} | val RMSE {va:.4f}")
        if va < best_rmse - 1e-5:
            best_rmse = va; patience = 0
            torch.save(model.state_dict(), os.path.join(cfg["run_dir"], "best.pt"))
        else:
            patience += 1
            if patience >= cfg["early_stop_patience"]:
                break

if __name__ == "__main__":
    import numpy as np
    main()
