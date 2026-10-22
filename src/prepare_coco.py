"""Download and extract COCO 2017 Validation (5,000 images + annotations).

Source: https://cocodataset.org (images under Flickr terms / CC licenses per
image, annotations under CC BY 4.0). Files are stored outside of Git:

* ``data/downloads/``          - original ZIP archives (resumable download)
* ``data/images/coco_val2017/`` - 5,000 JPEG images
* ``data/annotations/``        - instances_val2017.json, captions_val2017.json

Usage::

    python src/prepare_coco.py            # download (~1 GB) + extract
    python src/prepare_coco.py --skip-download   # only extract existing ZIPs
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # no torch import needed here
DOWNLOAD_DIR = ROOT / "data" / "downloads"
IMAGE_DIR = ROOT / "data" / "images" / "coco_val2017"
ANNOTATION_DIR = ROOT / "data" / "annotations"
ARCHIVES = {
    "val2017.zip": {
        "url": "http://images.cocodataset.org/zips/val2017.zip",
        "md5": "442b8da7639aecaf257c1dceb8ba8c80",
    },
    "annotations_trainval2017.zip": {
        "url": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
        "md5": "f4bbac642086de4f52a3fdda2de5fa2c",
    },
}
ANNOTATION_MEMBERS = [
    "annotations/instances_val2017.json",
    "annotations/captions_val2017.json",
    "annotations/instances_train2017.json",
]


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    """Download ``url`` to ``target``; resumes a partial file via HTTP Range."""
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = target.stat().st_size if target.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={existing}-"} if existing else {})
    with urllib.request.urlopen(request) as response:
        if existing and response.status != 206:  # server ignored Range -> restart
            existing = 0
        total = existing + int(response.headers.get("Content-Length", 0))
        with target.open("ab" if existing else "wb") as file:
            done = existing
            while chunk := response.read(1 << 20):
                file.write(chunk)
                done += len(chunk)
                print(f"\r  {target.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB", end="", flush=True)
    print()


def ensure_archive(name: str, skip_download: bool) -> Path:
    info = ARCHIVES[name]
    path = DOWNLOAD_DIR / name
    if not path.exists() or md5sum(path) != info["md5"]:
        if skip_download:
            raise FileNotFoundError(f"{path} missing or incomplete (use without --skip-download).")
        print(f"Downloading {info['url']}")
        download(info["url"], path)
    if md5sum(path) != info["md5"]:
        raise ValueError(f"MD5 mismatch for {path}; delete it and retry.")
    print(f"OK {name} (md5 {info['md5']})")
    return path


def extract_images(archive: Path) -> None:
    """Extract ``val2017/*.jpg`` flat into ``data/images/coco_val2017``."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.namelist() if m.startswith("val2017/") and m.endswith(".jpg")]
        for member in members:
            target = IMAGE_DIR / Path(member).name
            if not target.exists():
                with zf.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    print(f"{len(members)} images in {IMAGE_DIR}")


def extract_annotations(archive: Path) -> None:
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for member in ANNOTATION_MEMBERS:
            target = ANNOTATION_DIR / Path(member).name
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"Extracted {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-download", action="store_true", help="Only verify and extract existing ZIPs.")
    args = parser.parse_args()
    try:
        extract_images(ensure_archive("val2017.zip", args.skip_download))
        extract_annotations(ensure_archive("annotations_trainval2017.zip", args.skip_download))
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
