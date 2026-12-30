"""UC-2 / FR-2, FR-3: clean, label and split the data."""
import sys
from pathlib import Path
import pandas as pd
from PIL import Image
from dataset_layout import CAMERA_SPLITS

RAW, OUT = Path("data/raw"), Path("data/dataset")
LOCAL = Path("data/my_photos.csv")
COLS = ["path", "temp", "hum", "wind", "sun"]


def sun_label(night, condition):
    """BR-2: 0 Night, 1 Low, 2 Medium, 3 High, -1 unknown."""
    if night > 0.5:
        return 0
    c = str(condition).strip().lower()
    if c in ("", "nan", "unknown", "-9999", "n/a"):
        return -1
    if c == "clear":
        return 3
    if c in ("partly cloudy", "scattered clouds"):
        return 2
    return 1


def readable(path):
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except (OSError, SyntaxError):
        return False


def prepare_dataset(raw_dir=RAW, local_csv=LOCAL):
    meta_file = raw_dir / "metadata.csv"
    if not meta_file.exists():
        sys.exit("No downloaded data. Run download_data.py first (UC-1).")
    meta = pd.read_csv(meta_file, low_memory=False)
    lookup = {c.strip().lower(): c for c in meta.columns}

    def col(*names):
        for n in names:
            if n in lookup:
                return meta[lookup[n]]
        sys.exit(f"Column {names} not found. Available columns: {list(meta.columns)}")

    def number(series, low, high):
        v = pd.to_numeric(series, errors="coerce")
        return v.where(v.between(low, high))   # removes -9999 and similar

    df = pd.DataFrame({
        "cam": col("camid"), "file": col("filename"),
        "temp": number(col("tempm"), -60, 60),
        "hum": number(col("hum", "humidity"), 0, 100),
        "wind": number(col("wspdm"), 0, 200),   # BR-3: km/h
        "night": pd.to_numeric(col("night"), errors="coerce").fillna(0),
        "cond": col("conds"),
    })
    df["split"] = df.cam.astype(str).map(CAMERA_SPLITS)
    df = df[df.split.notna()].copy()
    df["path"] = [(raw_dir / split / str(f)).as_posix()
                  for split, f in zip(df.split, df.file)]
    df = df[df.path.map(lambda p: Path(p).exists())].copy()
    if df.empty:
        sys.exit("No images match the weather records. Run download_data.py again.")
    df["sun"] = [sun_label(n, c) for n, c in zip(df.night, df.cond)]
    df = df[df[["temp", "hum", "wind"]].notna().any(axis=1) | (df.sun >= 0)]
    print("Checking images...")
    df = df[df.path.map(readable)].copy()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        part = df[df.split == name]
        part[COLS].to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} images")

    (OUT / "local.csv").unlink(missing_ok=True)
    if local_csv.exists():
        rows = pd.read_csv(local_csv)
        found = rows.path.map(lambda p: Path(str(p)).exists() and readable(p))
        for p in rows.path[~found]:
            print(f"Skipped missing/unreadable local photo: {p}")
        rows[found].fillna({"sun": -1})[COLS].to_csv(OUT / "local.csv", index=False)
        print(f"local (test only): {int(found.sum())} photos")


if __name__ == "__main__":
    prepare_dataset()
