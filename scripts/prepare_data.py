"""Prépare le découpage stratifié de TrashNet (C4).

Usage :
    python scripts/prepare_data.py --source data/trashnet/dataset-resized

Le dossier --source doit contenir un sous-dossier par classe
(glass, paper, cardboard, plastic, metal, trash).
Le résultat est écrit dans data/splits/split.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision import config  # noqa: E402
from vision.data import (  # noqa: E402
    annotate_groups,
    build_split,
    count_duplicate_groups,
    save_split,
    scan_dataset,
    split_summary,
)


def main():
    parser = argparse.ArgumentParser(description="Découpage stratifié sans fuite (C4)")
    parser.add_argument("--source", default=str(config.DATA_DIR), help="dossier avec un sous-dossier par classe")
    parser.add_argument("--out", default=str(config.SPLIT_DIR / "split.json"))
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    print(f"Lecture de {args.source} ...")
    records = scan_dataset(args.source)
    if not records:
        raise SystemExit("Aucune image trouvée. Vérifiez le dossier --source.")

    print(f"{len(records)} images trouvées. Calcul des empreintes (doublons) ...")
    records = annotate_groups(records)
    dups = count_duplicate_groups(records)
    print(f"Groupes avec plus d'une image (doublons ou vues du même objet) : {dups}")

    split = build_split(records, seed=args.seed)
    save_split(split, args.out)

    summary = split_summary(split)
    print("\nRésumé du découpage :")
    print(f"{'classe':<12}" + "".join(f"{name:>8}" for name in ("train", "val", "test")))
    for c in config.CLASSES:
        print(f"{c:<12}" + "".join(f"{summary[name]['par_classe'][c]:>8}" for name in ("train", "val", "test")))
    print(f"{'TOTAL':<12}" + "".join(f"{summary[name]['total']:>8}" for name in ("train", "val", "test")))

    # Contrôle de fuite : aucun groupe dans deux ensembles.
    seen = {}
    leaks = 0
    for name, recs in split.items():
        for r in recs:
            if r["group"] in seen and seen[r["group"]] != name:
                leaks += 1
            seen[r["group"]] = name
    print(f"\nFuites de groupes entre ensembles : {leaks} (doit être 0)")
    print(f"Split écrit : {args.out}")

    meta = {"total_images": len(records), "groupes_doublons": dups, "fuites": leaks,
            "seed": args.seed, "resume": summary}
    meta_path = Path(args.out).with_name("split_info.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
