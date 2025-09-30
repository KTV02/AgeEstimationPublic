#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RUN THIS FILE FIRST TO DOWNLOAD MISSING ASSETS
Fetches specific files/folders from a Google Drive host and places them
into project-relative destinations.

Usage:
  python fetch_assets.py

- Auto-installs `gdown` if not present.
- Downloads the entire shared folder to a temporary staging directory.
- Locates required items by exact name (anywhere within the folder tree).
- Copies files, and merge-copies folders, to the specified relative paths.

If you prefer to keep the downloaded cache (for debugging), run with:
  KEEP_STAGING=1 python fetch_assets.py
"""

import os
import sys
import shutil
import tempfile
from pathlib import Path

# ----------------------------- CONFIG ---------------------------------

# Public Google Drive folder URL:
GDRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/17asnvDXbbFygKy27ofgrJZRngu44ygLS?usp=sharing"

# Exact filenames -> destination (relative to script directory)
FILES_DEST = {
    "model_final_d366fa.pkl": "newGait/densepose/cudafix/model_final_d366fa.pkl",
    "lipsync_expert.pth":     "features/lipsync_expert.pth",
    "yolov12n-face.pt":       "features/yolov12n-face.pt",
    "yolov12s-face.pt":       "features/yolov12s-face.pt",
    "yolov3-spp.weights":     "newGait/alphapose/yolov3-spp.weights",
    "mivolo_imbd.pth.tar":    "face/models/mivolo_imbd.pth.tar",
    "yolov8x_person_face.pt": "face/models/yolov8x_person_face.pt",
}

# Exact folder names -> destination directory (relative to script directory)
FOLDERS_DEST = {
    "model":           "newGait/alphapose/model",
    "pretrained":      "newGait/gmyolo/pretrained",
    "training_result": "newGait/gait/training_result",
}

# ----------------------------------------------------------------------


def info(msg): print(f"[info] {msg}")
def warn(msg): print(f"[warn] {msg}")
def err(msg):  print(f"[error] {msg}", file=sys.stderr)


def ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def copytree_merge(src_dir: Path, dst_dir: Path):
    """
    Merge-copy src_dir into dst_dir.
    Creates dst_dir if it doesn't exist. Overwrites files with same paths.
    """
    for root, dirs, files in os.walk(src_dir):
        rel = Path(root).relative_to(src_dir)
        target_root = dst_dir / rel
        target_root.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(Path(root) / f, target_root / f)


def find_unique_path_by_name(root_dir: Path, name: str, expect_dir: bool) -> Path:
    """
    Find a file or directory with the *exact* name anywhere under root_dir.
    Prefer shallower matches (closest to root). Warn if multiple.
    """
    matches = []
    for p in root_dir.rglob(name):
        if expect_dir and p.is_dir():
            matches.append(p)
        elif (not expect_dir) and p.is_file():
            matches.append(p)
    if not matches:
        raise FileNotFoundError(
            f"Could not find {'folder' if expect_dir else 'file'} named '{name}' inside the downloaded Drive folder."
        )
    matches.sort(key=lambda p: (len(p.relative_to(root_dir).parts), str(p)))
    if len(matches) > 1:
        warn(f"Multiple matches for '{name}'. Using: {matches[0]}")
    return matches[0]


def ensure_gdown():
    try:
        import gdown  # noqa: F401
    except ImportError:
        info("Installing gdown …")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "gdown"])
        # Re-try import
        import gdown  # noqa: F401


def download_gdrive_folder(folder_url: str, out_dir: Path):
    """
    Use gdown's recursive folder download into out_dir.
    """
    ensure_gdown()
    import gdown
    out_dir.mkdir(parents=True, exist_ok=True)
    info("Downloading Google Drive folder (recursive) …")
    # gdown.download_folder returns a list of downloaded paths (may be None for older versions)
    gdown.download_folder(
        url=folder_url,
        output=str(out_dir),
        quiet=False,
        use_cookies=False
    )
    info("Download complete.")


def main():
    script_root = Path(__file__).resolve().parent

    # Temporary staging directory (deleted at end unless KEEP_STAGING=1)
    keep = os.environ.get("KEEP_STAGING") == "1"
    tmp_ctx = tempfile.TemporaryDirectory()
    staging_dir = Path(tmp_ctx.name) / "gdrive_folder"

    try:
        download_gdrive_folder(GDRIVE_FOLDER_URL, staging_dir)

        # ----------------- Files -----------------
        for fname, rel_dest in FILES_DEST.items():
            src = find_unique_path_by_name(staging_dir, fname, expect_dir=False)
            dst = script_root / rel_dest
            info(f"Placing file: {src} -> {dst}")
            ensure_parent(dst)
            shutil.copy2(src, dst)

        # ----------------- Folders ---------------
        for folder_name, rel_dest in FOLDERS_DEST.items():
            src_dir = find_unique_path_by_name(staging_dir, folder_name, expect_dir=True)
            dst_dir = script_root / rel_dest
            info(f"Merging folder: {src_dir} -> {dst_dir}")
            dst_dir.mkdir(parents=True, exist_ok=True)
            copytree_merge(src_dir, dst_dir)

        info("Success: All requested files and folders have been placed.")

        if keep:
            # Preserve staging for inspection
            preserved = script_root / ".gdrive_staging_keep"
            if preserved.exists():
                shutil.rmtree(preserved)
            shutil.copytree(staging_dir, preserved)
            info(f"Staging preserved at: {preserved}")

    except Exception as e:
        err(str(e))
        sys.exit(1)
    finally:
        if not keep:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
