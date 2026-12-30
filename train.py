"""UC-3 / FR-4, FR-5: train the model and compare it with a baseline."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from model import CHECKPOINT, TRANSFORM, MicroclimateNet, load_model

NAMES = ["temp", "hum", "wind"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AUGMENT = transforms.Compose([transforms.RandomHorizontalFlip(), TRANSFORM])


class Photos(Dataset):
    def __init__(self, rows, transform):
        self.rows, self.transform = rows.reset_index(drop=True), transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        with Image.open(r.path) as im:
            x = self.transform(im.convert("RGB"))
        return x, torch.tensor(r[NAMES].to_numpy(dtype="float32")), int(r.sun)


def outputs(model, rows, stats, batch):
    model.eval()
    nums, suns = [], []
    with torch.no_grad():
        for x, _, _ in DataLoader(Photos(rows, TRANSFORM), batch_size=batch, num_workers=2):
            n, s = model(x.to(DEVICE))
            nums.append(n.cpu().numpy())
            suns.append(s.argmax(1).cpu().numpy())
    return np.concatenate(nums) * stats["std"] + stats["mean"], np.concatenate(suns)


def evaluate(model, rows, stats, batch=32):
    pred, sun = outputs(model, rows, stats, batch)
    result = {}
    for i, name in enumerate(NAMES):
        truth = rows[name].to_numpy(dtype=float)
        ok = ~np.isnan(truth)
        if ok.any():
            result[name] = {"model_mae": float(np.abs(pred[ok, i] - truth[ok]).mean()),
                            "baseline_mae": float(np.abs(stats["mean"][i] - truth[ok]).mean())}
    truth = rows.sun.to_numpy()
    ok = truth >= 0
    if ok.any():
        result["sun"] = {"model_acc": float((sun[ok] == truth[ok]).mean()),
                         "baseline_acc": float((truth[ok] == stats["mode"]).mean())}
    return result


def train_model(dataset_dir, epochs, batch, lr):
    files = {n: dataset_dir / f"{n}.csv" for n in ("train", "val", "test")}
    if not all(f.exists() for f in files.values()):
        sys.exit("No training data. Run prepare_data.py first.")
    data = {n: pd.read_csv(f) for n, f in files.items()}
    if any(d.empty for d in data.values()):
        sys.exit("A split is empty. Download more cameras and prepare again.")
    train = data["train"]
    known = train.sun[train.sun >= 0]
    stats = {"mean": train[NAMES].mean().to_numpy(),
             "std": train[NAMES].std().replace(0, 1).to_numpy(),
             "mode": int(known.mode()[0])}
    if np.isnan(stats["mean"]).any() or np.isnan(stats["std"]).any():
        sys.exit("Training data has no values for temperature, humidity or wind.")
    mean = torch.tensor(stats["mean"], dtype=torch.float32)
    std = torch.tensor(stats["std"], dtype=torch.float32)

    model = MicroclimateNet(pretrained=True).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loader = DataLoader(Photos(train, AUGMENT), batch_size=batch, shuffle=True, num_workers=2)
    smooth, cross = nn.SmoothL1Loss(), nn.CrossEntropyLoss()
    CHECKPOINT.parent.mkdir(exist_ok=True)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y, s in loader:
            x, s = x.to(DEVICE), s.to(DEVICE)
            y = ((y - mean) / std).to(DEVICE)
            numeric, sun = model(x)
            have, have_sun = ~torch.isnan(y), s >= 0   # ignore missing labels
            loss = numeric.sum() * 0
            if have.any():
                loss = loss + smooth(numeric[have], y[have])
            if have_sun.any():
                loss = loss + cross(sun[have_sun], s[have_sun])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()

        val = evaluate(model, data["val"], stats, batch)
        error = np.mean([val[n]["model_mae"] / stats["std"][i]
                         for i, n in enumerate(NAMES) if n in val])
        if "sun" in val:
            error += 1 - val["sun"]["model_acc"]
        print(f"epoch {epoch}: loss {total / len(loader):.3f}, validation error {error:.3f}")
        if error < best:
            best = error
            wind_mae = val.get("wind", {}).get("model_mae", float(stats["std"][2]))
            torch.save({"weights": model.state_dict(), "mean": stats["mean"].tolist(),
                        "std": stats["std"].tolist(), "mode": stats["mode"],
                        "wind_mae": float(wind_mae)}, CHECKPOINT)

    model = load_model()[0].to(DEVICE)
    report = {"test": evaluate(model, data["test"], stats, batch)}
    local = dataset_dir / "local.csv"
    if local.exists() and len(rows := pd.read_csv(local)):
        report["local"] = evaluate(model, rows, stats, batch)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    for name in NAMES:
        m = report["test"].get(name)
        if m and m["model_mae"] >= m["baseline_mae"]:
            print(f"WARNING (PER-3): {name} does not beat the baseline.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    a = p.parse_args()
    if a.epochs < 1:
        sys.exit("--epochs must be at least 1.")
    try:
        train_model(Path("data/dataset"), a.epochs, a.batch_size, a.lr)
    except torch.cuda.OutOfMemoryError:
        sys.exit("GPU memory is full. Run again with a smaller --batch-size, e.g. 16.")
