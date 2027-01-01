"""Tests du module vision (sans jeu de données réel)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision import config  # noqa: E402
from vision.data import annotate_groups, build_split  # noqa: E402
from vision.gradcam import GradCAM  # noqa: E402
from vision.metrics import confusion_matrix, macro_f1  # noqa: E402
from vision.models import build_model, find_last_conv  # noqa: E402
from vision.predict import doubt_summary, validate_image  # noqa: E402


def test_cnn_forward_shape():
    model = build_model("cnn", num_classes=6, pretrained=False)
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 6)


def test_resnet18_forward_shape():
    model = build_model("resnet18", num_classes=6, pretrained=False)
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 6)


def test_gradcam_shape_and_range():
    model = build_model("cnn", num_classes=6, pretrained=False)
    cam = GradCAM(model, find_last_conv(model)[1])
    try:
        heat, idx = cam(torch.randn(1, 3, 64, 64))
    finally:
        cam.remove()
    assert heat.ndim == 2
    assert 0.0 <= float(heat.min()) <= float(heat.max()) <= 1.0
    assert 0 <= idx < 6


def test_doubt_summary_high_confidence():
    probs = np.array([0.01, 0.01, 0.01, 0.92, 0.03, 0.02])
    res = doubt_summary(probs, threshold=0.60)
    assert res["matiere"] == "plastique"
    assert res["doute"] is False
    assert res["message"] is None
    assert len(res["top3"]) == 3
    assert res["top3"][0][0] == "plastique"


def test_doubt_summary_low_confidence():
    probs = np.array([0.30, 0.25, 0.15, 0.10, 0.10, 0.10])
    res = doubt_summary(probs, threshold=0.60)
    assert res["doute"] is True
    assert res["message"]


def test_validate_image_rejects_bad_format(tmp_path):
    p = tmp_path / "photo.gif"
    p.write_bytes(b"GIF89a")
    try:
        validate_image(p)
        assert False, "aurait dû refuser le format"
    except ValueError:
        pass


def test_validate_image_rejects_missing():
    try:
        validate_image("fichier_absent.jpg")
        assert False, "aurait dû refuser"
    except ValueError:
        pass


def test_split_no_leak_and_complete(tmp_path):
    # Crée 12 petites images : 6 par classe, avec 3 groupes de doublons.
    records = []
    classes = {"a": "verre", "b": "plastique"}
    for i in range(12):
        cls_dir = tmp_path / (list(classes.keys())[i % 2])
        cls_dir.mkdir(exist_ok=True)
        f = cls_dir / f"img{i}.png"
        # Deux images identiques = même groupe.
        color = (i % 3 * 80, 20, 20)
        Image.new("RGB", (32, 32), color).save(f)
        records.append({"path": str(f), "label": list(classes.values())[i % 2]})

    records = annotate_groups(records)
    split = build_split(records, seed=42)

    all_paths = {r["path"] for r in records}
    seen = {}
    for name, recs in split.items():
        for r in recs:
            assert r["path"] not in seen, "une image dans deux ensembles"
            seen[r["path"]] = name
    assert set(seen) == all_paths, "toutes les images doivent être utilisées"

    # Un groupe ne doit jamais apparaître dans deux ensembles.
    group_split = {}
    for name, recs in split.items():
        for r in recs:
            if r["group"] in group_split:
                assert group_split[r["group"]] == name, "fuite de groupe entre ensembles"
            group_split[r["group"]] = name


def test_macro_f1_perfect():
    cm = confusion_matrix([0, 1, 2], [0, 1, 2], 3)
    f1, per = macro_f1(cm)
    assert f1 == 1.0
    assert per == [1.0, 1.0, 1.0]


def test_config_has_six_classes():
    assert len(config.CLASSES) == 6
