"""Tableau comparatif des modèles (C3) à partir des fichiers results/eval_*.json.

Usage :
    python scripts/compare_models.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision import config  # noqa: E402


def main():
    results_dir = config.RESULTS_DIR
    files = sorted(results_dir.glob("eval_*.json"))
    if not files:
        raise SystemExit("Aucun résultat. Lancez d'abord vision.evaluate.")

    rows = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
        rows.append({
            "modele": r.get("modele", f.stem),
            "f1_macro": r.get("macro_f1", 0.0),
            "objectif": r.get("objectif_f1", 0.0),
            "f1_atteint": r.get("f1_atteint", False),
            "accuracy": r.get("accuracy", 0.0),
            "erreurs": r.get("nb_erreurs", 0),
            "verre_plastique": r.get("verre_plastique", 0),
            "doute": r.get("doute", {}),
        })

    lines = [
        "| Modèle | F1 macro (test) | Objectif | Objectif atteint | Accuracy | Erreurs | Confusions verre<->plastique | Doute signalé |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        d = r["doute"]
        doute_txt = f"{d['signalees']}/{d['total']}" if d.get("total") else "-"
        lines.append(
            f"| {r['modele']} | {r['f1_macro']:.3f} | {r['objectif']:.2f} | "
            f"{'oui' if r['f1_atteint'] else 'non'} | {r['accuracy']:.3f} | "
            f"{r['erreurs']} | {r['verre_plastique']} | {doute_txt} |"
        )
    table = "\n".join(lines)
    out = results_dir / "comparaison.md"
    out.write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"\nTableau écrit : {out}")


if __name__ == "__main__":
    main()
