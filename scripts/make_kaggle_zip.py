"""Reconstruit kaggle_upload/trimalin_vision.zip (dataset Kaggle « trimalin-vision »).

Usage : python scripts/make_kaggle_zip.py
Le zip contient : trashnet/, splits/, doute/, vision/, scripts/, notebooks/, requirements.txt
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_upload" / "trimalin_vision.zip"

MAPPING = [
    ("data/trashnet", "trashnet"),
    ("data/splits", "splits"),
    ("data/doute", "doute"),
    ("vision", "vision"),
    ("scripts", "scripts"),
    ("notebooks", "notebooks"),
]
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints"}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in MAPPING:
            base = ROOT / src
            for root, dirs, files in os.walk(base):
                dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
                for f in files:
                    if f.endswith((".pyc", ".pth", ".pt")):
                        continue
                    p = Path(root) / f
                    rel = p.relative_to(base).as_posix()
                    z.write(p, f"{arc}/{rel}")
        req = ROOT / "requirements.txt"
        if req.exists():
            z.write(req, "requirements.txt")
    print("Zip ecrit :", OUT, "|", round(OUT.stat().st_size / 1e6, 1), "Mo")


if __name__ == "__main__":
    main()
