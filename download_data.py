"""UC-1 / FR-1: download SkyFinder weather records and camera images.
Usage: python download_data.py 858 3888 4795"""
import shutil, sys, zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlretrieve
from dataset_layout import CAMERA_SPLITS

BASE = "https://cs.valdosta.edu/~rpmihail/skyfinder"
RAW = Path("data/raw")


def fetch(url, dest):
    if dest.exists():
        return
    part = dest.with_name(dest.name + ".part")
    def progress(blocks, size, total):
        if total > 0:
            print(f"\r  {dest.name}: {min(100, blocks * size * 100 // total)}%", end="")
    urlretrieve(url, part, progress)
    print()
    part.rename(dest)


def download_cameras(camera_ids):
    unknown = [cam for cam in camera_ids if cam not in CAMERA_SPLITS]
    if unknown:
        supported = ", ".join(CAMERA_SPLITS)
        sys.exit(f"Unknown camera ID(s): {', '.join(unknown)}. Supported IDs: {supported}.")
    RAW.mkdir(parents=True, exist_ok=True)
    try:
        fetch(f"{BASE}/analysis/complete_table_with_mcr.csv", RAW / "metadata.csv")
    except (URLError, OSError) as e:
        sys.exit(f"Could not download weather records: {e}. Check the internet and run again.")
    for cam in camera_ids:
        archive = RAW / f"{cam}.zip"
        try:
            fetch(f"{BASE}/images/{cam}.zip", archive)
            out = RAW / CAMERA_SPLITS[cam]
            out.mkdir(exist_ok=True)
            with zipfile.ZipFile(archive) as z:
                for name in z.namelist():
                    if name.lower().endswith((".jpg", ".jpeg", ".png")):
                        with z.open(name) as src, open(out / Path(name).name, "wb") as dst:
                            shutil.copyfileobj(src, dst)
            print(f"Camera {cam} ready.")
        except HTTPError as e:
            print(f"Camera {cam} skipped (server returned {e.code}; unknown ID?).")
        except (URLError, OSError, zipfile.BadZipFile) as e:
            archive.unlink(missing_ok=True)
            print(f"Camera {cam} failed: {e}. Run the command again.")


if __name__ == "__main__":
    ids = sys.argv[1:]
    if not ids or not all(i.isdigit() for i in ids):
        sys.exit("Usage: python download_data.py <camera_id> [<camera_id> ...]")
    download_cameras(ids)
