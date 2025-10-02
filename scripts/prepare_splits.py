
import os, json, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--data_root", required=True)
ap.add_argument("--train", nargs="+", default=["2022-09","2022-10"])
ap.add_argument("--val", nargs="+", default=["2022-11"])
ap.add_argument("--test", nargs="+", default=["2022-12"])
args = ap.parse_args()

outd = os.path.join(args.data_root, "splits")
os.makedirs(outd, exist_ok=True)
with open(os.path.join(outd, "split.json"), "w") as f:
    json.dump({"train": args.train, "val": args.val, "test": args.test}, f, indent=2)
print("Wrote", os.path.join(outd, "split.json"))
