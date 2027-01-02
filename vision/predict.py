"""Prédiction : top 3, score, signalement du doute (F2, F4) et Grad-CAM (F3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from vision import config
from vision.data import get_transforms
from vision.gradcam import GradCAM, overlay_cam
from vision.models import find_last_conv


def validate_image(path: str | Path) -> Path:
    """F1 : JPG ou PNG, 10 Mo au plus, sinon erreur claire."""
    p = Path(path)
    if not p.is_file():
        raise ValueError("Fichier introuvable.")
    if p.suffix.lower() not in config.ALLOWED_EXTENSIONS:
        raise ValueError("Format non accepté. Utilisez une image JPG ou PNG.")
    if p.stat().st_size > config.MAX_IMAGE_BYTES:
        raise ValueError("Image trop lourde. 10 Mo au plus.")
    return p


def doubt_summary(
    probs: np.ndarray,
    classes: list[str] | None = None,
    threshold: float = config.DOUBT_THRESHOLD,
    margin_threshold: float | None = None,
) -> dict:
    """Transforme des probabilités en réponse JSON pour l'agent.

    - matiere : la classe la plus probable
    - confiance : son score
    - top3 : les 3 classes les plus probables avec leur score
    - doute : True si la confiance est sous le seuil, ou si la marge
      (1re classe - 2e classe) est sous margin_threshold (si donné)
    """
    classes = classes or config.CLASSES
    probs = np.asarray(probs, dtype=np.float64)
    order = np.argsort(probs)[::-1]
    top3 = [[classes[int(i)], round(float(probs[i]), 4)] for i in order[:3]]
    conf = float(probs[order[0]])
    margin = conf - float(probs[order[1]])
    doubt = conf < threshold or (margin_threshold is not None and margin < margin_threshold)
    return {
        "matiere": classes[int(order[0])],
        "confiance": round(conf, 4),
        "top3": top3,
        "doute": bool(doubt),
        "message": config.DOUBT_MESSAGE if doubt else None,
    }


@torch.no_grad()
def predict_probs(
    model: torch.nn.Module,
    image: Image.Image,
    device: str = "cpu",
    img_size: int = config.IMG_SIZE,
) -> np.ndarray:
    """Probabilités des 6 classes pour une image PIL."""
    model.eval()
    x = get_transforms(False, img_size)(image.convert("RGB")).unsqueeze(0).to(device)
    return torch.softmax(model(x), dim=1)[0].cpu().numpy()


def predict_image(
    image_path: str | Path,
    model: torch.nn.Module,
    device: str = "cpu",
    threshold: float = config.DOUBT_THRESHOLD,
    gradcam_out: str | Path | None = None,
) -> dict:
    """Analyse complète d'une photo : matière, top 3, doute et Grad-CAM.

    Si gradcam_out est donné, l'image avec la carte de chaleur est sauvegardée.
    """
    p = validate_image(image_path)
    image = Image.open(p).convert("RGB")

    probs = predict_probs(model, image, device)
    result = doubt_summary(probs, threshold=threshold)

    if gradcam_out is not None:
        model.eval()
        x = get_transforms(False)(image).unsqueeze(0).to(device)
        cam = GradCAM(model, find_last_conv(model)[1])
        try:
            heat, _ = cam(x)
        finally:
            cam.remove()
        overlay = overlay_cam(image, heat)
        out_path = Path(gradcam_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(out_path)
        result["gradcam"] = str(out_path)

    return result
