"""
download_data.py — get a real/fake face dataset onto disk, no Kaggle login.

Two modes:

1. Hugging Face (default). Downloads the public dataset
   `pujanpaudel/deepfake_face_classification` straight from the HF hub
   with plain HTTPS — public repos need no account and no token.
   The set has 32,134 balanced face images (16,060 real / 16,060 fake)
   derived from DF40 (40 deepfake techniques: face-swap, reenactment,
   entire-face synthesis, face editing). It ships its own train/val/test
   folders; we deliberately pool them and let prep_data.py make our own
   fixed-seed splits, so train/val/test are always comparable across runs.

   Files are fetched one by one from the resolve endpoint; downloads are
   resumable (files already on disk with the right size are skipped).

2. Local folder (--source-dir). Accepts ANY folder laid out as
       <dir>/real/*.jpg
       <dir>/fake/*.jpg
   (searched recursively) and copies it into the same output layout.
   Use this for the Kaggle "140k Real and Fake Faces" set: download it
   from Kaggle once, unzip, point --source-dir at it.

Output layout (both modes):
    <out>/real/…   <out>/fake/…

Usage:
    python download_data.py                      # HF default -> data_raw/
    python download_data.py --max-per-class 3000 # quick subset for a smoke run
    python download_data.py --source-dir D:\\datasets\\140k-real-and-fake-faces
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path

from detector_common import IMG_EXTS

DEFAULT_REPO = "pujanpaudel/deepfake_face_classification"
HF_API = "https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true&limit=1000"
HF_RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def class_from_path(path: str) -> str | None:
    """Guess 'real'/'fake' from any path segment or the filename.

    HF imagefolder datasets nest class names in the path, e.g.
    train/real/img001.jpg or train/fake/img002.jpg.
    """
    for seg in Path(path).parts:
        s = seg.lower()
        if "fake" in s:
            return "fake"
        if "real" in s:
            return "real"
    return None


def list_hf_files(repo: str) -> list[tuple[str, int | None]]:
    """List (path, size) for every file in the HF repo, following pagination."""
    url = HF_API.format(repo=repo)
    files: list[tuple[str, int | None]] = []
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "deepfake-detector/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            entries = json.loads(resp.read())
            link_header = resp.headers.get("Link", "")
        for e in entries:
            if e.get("type") == "file":
                files.append((e["path"], e.get("size")))
        url = None
        for part in link_header.split(","):
            if 'rel="next"' in part:
                url = part.split(";")[0].strip().strip("<>")
    return files


def download_one(url: str, dest: Path, expected_size: int | None, retries: int = 3) -> bool:
    if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
        return True  # already downloaded (resume)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "deepfake-detector/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
                shutil.copyfileobj(resp, fh, length=1024 * 256)
            return True
        except Exception as exc:
            if attempt == retries - 1:
                print(f"  ! failed {dest.name}: {exc}")
                return False
            time.sleep(2 * (attempt + 1))
    return False


def download_from_hf(repo: str, out: Path, max_per_class: int | None) -> dict[str, int]:
    print(f"Listing files in HF dataset {repo} …")
    all_files = list_hf_files(repo)
    images = [(p, s) for p, s in all_files if Path(p).suffix.lower() in IMG_EXTS]
    print(f"  {len(images)} image files found in the repo")

    counts = {"real": 0, "fake": 0}
    skipped_unknown = 0
    for i, (path, size) in enumerate(images, 1):
        cls = class_from_path(path)
        if cls is None:
            skipped_unknown += 1
            continue
        if max_per_class is not None and counts[cls] >= max_per_class:
            continue
        # Prefix with the parent folders so files from different splits
        # with the same name never overwrite each other.
        safe_prefix = "_".join(Path(path).parts[:-1])
        dest = out / cls / (f"{safe_prefix}_{Path(path).name}" if safe_prefix else Path(path).name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if download_one(HF_RESOLVE.format(repo=repo, path=urllib.parse.quote(path)), dest, size):
            counts[cls] += 1
        if i % 500 == 0:
            print(f"  …{i}/{len(images)} processed (real={counts['real']}, fake={counts['fake']})")
    if skipped_unknown:
        print(f"  ! {skipped_unknown} images skipped: no real/fake marker in their path")
    return counts


def copy_from_local(source_dir: Path, out: Path, max_per_class: int | None) -> dict[str, int]:
    counts = {"real": 0, "fake": 0}
    for cls in ("real", "fake"):
        src_dir = source_dir / cls
        if not src_dir.is_dir():
            raise SystemExit(f"Expected a '{cls}' folder inside {source_dir} — layout must be real/ + fake/")
        files = sorted(p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if max_per_class is not None:
            files = files[:max_per_class]
        dest_dir = out / cls
        dest_dir.mkdir(parents=True, exist_ok=True)
        for j, p in enumerate(files):
            dest = dest_dir / p.name
            if dest.exists():  # name collision across nested subfolders
                dest = dest_dir / f"{j}_{p.name}"
            shutil.copy2(p, dest)
            counts[cls] += 1
        print(f"  {cls}: copied {counts[cls]} images")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_raw", help="output folder (default: data_raw)")
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"HF dataset repo id (default: {DEFAULT_REPO})")
    ap.add_argument("--source-dir", default=None, help="local folder with real/ and fake/ subfolders (skips HF)")
    ap.add_argument("--max-per-class", type=int, default=None, help="cap images per class (quick smoke runs)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.source_dir:
        print(f"Copying from local folder {args.source_dir} …")
        counts = copy_from_local(Path(args.source_dir), out, args.max_per_class)
    else:
        counts = download_from_hf(args.repo, out, args.max_per_class)

    print(f"\nDone. real={counts['real']}  fake={counts['fake']}  ->  {out}/")
    print("Next step: python prep_data.py --src", args.out)


if __name__ == "__main__":
    main()
