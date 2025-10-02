
import os, yaml, math
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from src.geoembed_downscaler.models.unet import SmallUNet
from src.geoembed_downscaler.data.embeddings import load_embeddings
from src.geoembed_downscaler.data.coarse import load_coarse_month, resample_to_fine
from src.geoembed_downscaler.data.stations import idw_rasterize

class TileDataset(Dataset):
    def __init__(self, months, data_root, fine_profile):
        self.months = months
        self.root = data_root
        self.fine_profile = fine_profile

    def __len__(self): return len(self.months)
    def __getitem__(self, i):
        m = self.months[i]
        E, prof = load_embeddings(os.path.join(self.root, "embeddings", f"E_{m}.npy"))
        H, W, D = E.shape
        nc_path = os.path.join(self.root, "coarse", "coarse_anom_2022.nc")
        coarse, cprof = load_coarse_month(nc_path, "anom", m)
        coarse_up = resample_to_fine(coarse, cprof, (H,W), self.fine_profile, method="bilinear")
        tgt, mask = idw_rasterize(os.path.join(self.root, "stations", "stations_2022.csv"), m, self.fine_profile)
        # pick 4 channels max to keep small
        Ein = E[..., :3]
        x = np.concatenate([Ein, coarse_up[...,None]], axis=-1).transpose(2,0,1)
        y = tgt[None, ...]
        return (x.astype(np.float32), y.astype(np.float32))

def main():
    cfg = yaml.safe_load(open("configs/example_mlp_temp.yaml"))
    run_dir = os.path.join(cfg["run_dir"], "unet")
    os.makedirs(run_dir, exist_ok=True)
    fine_profile = np.load(os.path.join(cfg["data_root"], "geo_profile.npy"), allow_pickle=True).item()

    train_ds = TileDataset(cfg["train_months"], cfg["data_root"], fine_profile)
    val_ds   = TileDataset(cfg["val_months"],   cfg["data_root"], fine_profile)

    model = SmallUNet(in_ch=4, base=16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def loop(ds, train=True):
        loader = DataLoader(ds, batch_size=1, shuffle=train, num_workers=0)
        se, n = 0.0, 0
        if train: model.train()
        else: model.eval()
        for x, y in loader:
            x = x.to(device); y = y.to(device)
            if train:
                opt.zero_grad()
                pred = model(x).squeeze(1)
                loss = torch.mean((pred - y.squeeze(1))**2)
                loss.backward()
                opt.step()
            else:
                with torch.no_grad():
                    pred = model(x).squeeze(1)
                    loss = torch.mean((pred - y.squeeze(1))**2)
            se += float(loss) * y.numel()
            n += y.numel()
        return math.sqrt(se/n)

    best = 1e9; patience = 0
    for ep in range(10):
        tr = loop(train_ds, True)
        va = loop(val_ds, False)
        print(f"Epoch {ep+1}: train {tr:.4f} | val {va:.4f}")
        if va < best - 1e-5:
            best = va; patience = 0
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
        else:
            patience += 1
            if patience >= 3: break

if __name__ == "__main__":
    main()
