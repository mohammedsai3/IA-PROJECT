"""Recadre des objets TACO pour le test externe (au moins 100 objets).

Usage :
    python scripts/taco_crop.py --annotations data/taco/annotations.json --images data/taco/images --out data/taco_crops --limit 100

Le fichier TACO est au format COCO :
- annotations : bbox [x, y, w, h], category_id, image_id
- categories : id, name, supercategory

Les supercatégories TACO sont traduites vers nos 6 classes.
Vérifiez la correspondance après le premier lancement (fichier manifest.csv).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from vision import config  # noqa: E402

# Correspondance supercatégorie -> classe TriMalin.
SUPERCATEGORY_MAP = {
    "glass": "verre",
    "paper": "papier",
    "cardboard": "carton",
    "metal": "metal",
    "plastic": "plastique",
}
# Secours par mot-clé dans le nom de la catégorie.
NAME_KEYWORDS = [
    ("cardboard", "carton"), ("carton", "carton"), ("paper", "papier"),
    ("glass", "verre"), ("metal", "metal"), ("can", "metal"),
    ("plastic", "plastique"), ("bottle", "plastique"),
]


def map_category(cat: dict) -> str:
    sup = str(cat.get("supercategory", "")).lower()
    if sup in SUPERCATEGORY_MAP:
        return SUPERCATEGORY_MAP[sup]
    name = str(cat.get("name", "")).lower()
    for keyword, label in NAME_KEYWORDS:
        if keyword in name:
            return label
    return "autres"


def main():
    parser = argparse.ArgumentParser(description="Recadrage TACO pour le test externe")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", default="data/taco_crops")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--margin", type=float, default=0.05, help="marge autour de la boîte (fraction)")
    args = parser.parse_args()

    with open(args.annotations, encoding="utf-8") as f:
        taco = json.load(f)
    images = {im["id"]: im for im in taco["images"]}
    cats = {c["id"]: c for c in taco["categories"]}

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = []
    counts = {c: 0 for c in config.CLASSES}

    for ann in taco["annotations"]:
        if len(manifest) >= args.limit:
            break
        if "bbox" not in ann or "category_id" not in ann:
            continue
        cat = cats.get(ann["category_id"])
        im_info = images.get(ann["image_id"])
        if cat is None or im_info is None:
            continue
        src = Path(args.images) / im_info.get("file_name", "")
        if not src.is_file():
            continue
        label = map_category(cat)

        try:
            with Image.open(src) as im:
                im = im.convert("RGB")
                x, y, w, h = ann["bbox"]
                mx, my = w * args.margin, h * args.margin
                left = max(0, int(x - mx))
                top = max(0, int(y - my))
                right = min(im.width, int(x + w + mx))
                bottom = min(im.height, int(y + h + my))
                if right - left < 20 or bottom - top < 20:
                    continue
                crop = im.crop((left, top, right, bottom))
                dst_dir = out_root / label
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / f"taco_{ann.get('id', len(manifest))}.jpg"
                crop.save(dst, quality=95)
        except Exception as e:  # image illisible : on continue
            print(f"Image ignorée {src}: {e}")
            continue

        counts[label] += 1
        manifest.append({
            "fichier": str(dst),
            "id_taco": ann.get("id"),
            "categorie_taco": cat.get("name"),
            "supercategorie": cat.get("supercategory"),
            "classe": label,
        })

    with open(out_root / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()) if manifest else ["fichier"])
        writer.writeheader()
        writer.writerows(manifest)

    print(f"{len(manifest)} objets recadrés dans {out_root}")
    for c in config.CLASSES:
        print(f"  {c}: {counts[c]}")
    print("Vérifiez la correspondance dans manifest.csv.")


if __name__ == "__main__":
    main()
