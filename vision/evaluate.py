"""Évaluation sur le test TrashNet et signalement du doute (F4).

Exemple :
    python -m vision.evaluate --checkpoint models/resnet18.pth
    python -m vision.evaluate --checkpoint models/resnet18.pth --doute-dir data/doute
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from vision import config
from vision.data import TrashDataset, get_transforms, load_split
from vision.metrics import accuracy, confusion_matrix, macro_f1
from vision.models import load_checkpoint
from vision.predict import predict_probs


def evaluate_split(model, records, device="cpu", batch_size=32) -> dict:
    ds = TrashDataset(records, get_transforms(False))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    model.eval()
    all_probs, y_true = [], []
    with torch.no_grad():
        for x, y in loader:
            all_probs.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
            y_true.extend(y.tolist())
    probs = np.concatenate(all_probs, axis=0)
    y_true = np.asarray(y_true)
    y_pred = probs.argmax(axis=1)

    cm = confusion_matrix(y_true, y_pred, len(config.CLASSES))
    f1, per_class = macro_f1(cm)
    return {
        "macro_f1": f1,
        "accuracy": accuracy(cm),
        "f1_par_classe": dict(zip(config.CLASSES, [round(v, 4) for v in per_class])),
        "matrice_confusion": cm.tolist(),
        "probs": probs,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def calibrate_doute(model, val_records, device="cpu",
                    rate=None, batch_size=32) -> dict:
    """Calcule les seuils de doute sur la validation (jamais sur les photos doute).

    On refuse `rate` des images de validation (20 % par défaut) : seuil sur la
    confiance (probabilité max) et seuil sur la marge (1re - 2e probabilité).
    """
    if rate is None:
        rate = config.DOUBT_CALIBRATION_RATE
    ds = TrashDataset(val_records, get_transforms(False))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    model.eval()
    confs, margins = [], []
    with torch.no_grad():
        for x, _ in loader:
            probs = torch.softmax(model(x.to(device)), dim=1).cpu().numpy()
            s = np.sort(probs, axis=1)[:, ::-1]
            confs.extend(s[:, 0].tolist())
            margins.extend((s[:, 0] - s[:, 1]).tolist())
    return {
        "confiance": round(float(np.percentile(confs, rate * 100)), 4),
        "marge": round(float(np.percentile(margins, rate * 100)), 4),
        "taux_refus": rate,
        "n_val": len(confs),
    }


def evaluate_doute(model, folder, device="cpu", threshold=config.DOUBT_THRESHOLD,
                   margin_threshold=None) -> dict:
    """Compte combien d'images douteuses sont signalées (objectif : >= 14 / 20)."""
    folder = Path(folder)
    files = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in config.ALLOWED_EXTENSIONS
    )
    rows = []
    for f in files:
        with Image.open(f) as img:
            probs = predict_probs(model, img.convert("RGB"), device)
        s = np.sort(probs)[::-1]
        conf = float(s[0])
        marge = float(s[0] - s[1])
        signalee = conf < threshold or (margin_threshold is not None and marge < margin_threshold)
        rows.append({
            "image": str(f),
            "matiere": config.CLASSES[int(probs.argmax())],
            "confiance": round(conf, 4),
            "marge": round(marge, 4),
            "signalee": bool(signalee),
        })
    signalees = sum(1 for r in rows if r["signalee"])
    return {
        "total": len(files),
        "signalees": signalees,
        "objectif": config.TARGET_DOUTE_SIGNALEES,
        "atteint": signalees >= config.TARGET_DOUTE_SIGNALEES,
        "seuil": threshold,
        "seuil_marge": margin_threshold,
        "details": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Évaluation du modèle de vision TriMalin")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default=str(config.SPLIT_DIR / "split.json"))
    parser.add_argument("--doute-dir", default=None)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Seuil de confiance fixe. Par défaut : seuils calibrés sur la validation.")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_checkpoint(args.checkpoint, device)
    split = load_split(args.split)
    test_records = split["test"]
    if not test_records:
        raise SystemExit("Le split n'a pas d'ensemble de test.")

    res = evaluate_split(model, test_records, device)
    probs, y_true, y_pred = res.pop("probs"), res["y_true"].tolist(), res["y_pred"].tolist()
    res.pop("y_true"), res.pop("y_pred")
    res["modele"] = ckpt.get("architecture")
    res["seuil_doute"] = args.threshold or config.DOUBT_THRESHOLD
    res["objectif_f1"] = (
        config.TARGET_F1_CNN if ckpt.get("architecture") == "cnn" else config.TARGET_F1_PRETRAINED
    )
    res["f1_atteint"] = res["macro_f1"] >= res["objectif_f1"]

    # Erreurs : utiles pour analyser au moins 10 erreurs dans le rapport.
    errors = []
    for r, t, p, pr in zip(test_records, y_true, y_pred, probs):
        if t != p:
            errors.append({
                "image": r["path"],
                "vraie_classe": config.CLASSES[int(t)],
                "classe_predite": config.CLASSES[int(p)],
                "confiance": round(float(pr[p]), 4),
            })
    errors.sort(key=lambda e: e["confiance"], reverse=True)
    res["nb_erreurs"] = len(errors)
    res["erreurs"] = errors

    # Confusions verre <-> plastique (cas demandé dans le rapport).
    i_verre, i_plastique = config.CLASS_TO_IDX["verre"], config.CLASS_TO_IDX["plastique"]
    cm = np.asarray(res["matrice_confusion"])
    res["verre_plastique"] = int(cm[i_verre, i_plastique] + cm[i_plastique, i_verre])

    if args.doute_dir:
        if args.threshold is None:
            arch = ckpt.get("architecture")
            rate = config.DOUBT_CALIBRATION_RATE_BY_MODEL.get(arch, config.DOUBT_CALIBRATION_RATE)
            seuils = calibrate_doute(model, split["val"], device, rate=rate)
            res["doute"] = evaluate_doute(model, args.doute_dir, device,
                                          seuils["confiance"], seuils["marge"])
            res["doute"]["seuils"] = seuils
            res["seuil_doute"] = seuils["confiance"]
        else:
            res["doute"] = evaluate_doute(model, args.doute_dir, device, args.threshold)

    out_path = Path(args.out) if args.out else config.RESULTS_DIR / f"eval_{ckpt.get('architecture')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"Modèle : {res['modele']} | F1 macro test = {res['macro_f1']:.3f} "
          f"(objectif {res['objectif_f1']} -> {'OK' if res['f1_atteint'] else 'NON ATTEINT'})")
    print(f"Accuracy = {res['accuracy']:.3f} | erreurs = {res['nb_erreurs']} | verre<->plastique = {res['verre_plastique']}")
    if "doute" in res:
        d = res["doute"]
        if "seuils" in d:
            s = d["seuils"]
            print(f"Seuils doute calibrés sur {s['n_val']} images de validation "
                  f"({int(round(s['taux_refus'] * 100))} % de refus) : "
                  f"confiance < {s['confiance']} ou marge < {s['marge']}")
        print(f"Doute signalé : {d['signalees']}/{d['total']} (objectif {d['objectif']} -> "
              f"{'OK' if d['atteint'] else 'NON ATTEINT'})")
    print(f"Résultats : {out_path}")


if __name__ == "__main__":
    main()
