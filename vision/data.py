"""Données : lecture de TrashNet, augmentation, découpage sans fuite (C4)."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from vision import config


def dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Empreinte visuelle simple d'une image (64 bits en texte).

    Deux images avec la même empreinte sont considerées comme des doublons
    ou des vues du même objet. Elles restent donc dans le même ensemble.
    """
    img = image.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.int16)
    bits = arr[:, 1:] > arr[:, :-1]
    return "".join("1" if b else "0" for b in bits.flatten())


def scan_dataset(root: str | Path) -> list[dict]:
    """Lit un dossier au format ImageFolder (un sous-dossier par classe).

    Accepte les noms de dossiers de TrashNet (glass, paper, ...) ou nos
    noms de classes (verre, papier, ...).
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dossier de données introuvable : {root}")

    records = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        raw = class_dir.name.lower()
        label = config.TRASHNET_TO_CLASS.get(raw, raw)
        if label not in config.CLASS_TO_IDX:
            continue
        for f in sorted(class_dir.rglob("*")):
            if f.is_file() and f.suffix.lower() in config.ALLOWED_EXTENSIONS:
                records.append({"path": str(f), "label": label})
    return records


def annotate_groups(records: list[dict]) -> list[dict]:
    """Ajoute une clé 'group' à chaque image (empreinte visuelle + classe).

    La classe fait partie de la clé : deux images de classes différentes qui se
    ressemblent ne sont pas des doublons.
    """
    for r in records:
        with Image.open(r["path"]) as img:
            r["group"] = f"{r['label']}:{dhash(img)}"
    return records


def build_split(
    records: list[dict],
    seed: int = config.SEED,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, list[dict]]:
    """Découpage stratifié par classe, sans fuite entre les ensembles.

    Les images d'un même groupe (même empreinte) vont toujours dans le
    même ensemble : train, val ou test. Jamais dans deux ensembles.
    """
    if not records:
        raise ValueError("Aucun enregistrement à découper.")
    if not records[0].get("group"):
        raise ValueError("Appeler annotate_groups() avant build_split().")

    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_class[r["label"]].append(r)

    split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    names = ("train", "val", "test")

    for label in sorted(by_class):
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in by_class[label]:
            groups[r["group"]].append(r)
        group_list = list(groups.values())
        rng.shuffle(group_list)
        # Les gros groupes d'abord : le découpage reste équilibré.
        group_list.sort(key=len, reverse=True)

        n = len(by_class[label])
        targets = {name: fractions[i] * n for i, name in enumerate(names)}
        counts = {name: 0 for name in names}
        for group in group_list:
            # On donne le groupe à l'ensemble qui a le plus grand manque.
            best = max(names, key=lambda name: targets[name] - counts[name])
            split[best].extend(group)
            counts[best] += len(group)

    return split


def count_duplicate_groups(records: list[dict]) -> int:
    """Nombre de groupes qui contiennent plus d'une image."""
    groups: dict[str, int] = defaultdict(int)
    for r in records:
        groups[r["group"]] += 1
    return sum(1 for size in groups.values() if size > 1)


def split_summary(split: dict[str, list[dict]]) -> dict:
    """Compte les images par ensemble et par classe (pour le rapport)."""
    summary = {}
    for name, records in split.items():
        per_class = {c: 0 for c in config.CLASSES}
        for r in records:
            per_class[r["label"]] += 1
        summary[name] = {"total": len(records), "par_classe": per_class}
    return summary


def save_split(split: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=2)


def load_split(path: str | Path) -> dict[str, list[dict]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_transforms(train: bool, img_size: int = config.IMG_SIZE):
    """Transformations des images.

    train=True : augmentation obligatoire (TrashNet est petit, 2 527 images).
    train=False : seulement redimensionnement + centre + normalisation.
    """
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(config.MEAN, config.STD),
        ])
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD),
    ])


class TrashDataset(Dataset):
    """Jeu de données à partir d'une liste d'enregistrements du split."""

    def __init__(self, records: list[dict], transform=None):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        with Image.open(r["path"]) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
        return img, config.CLASS_TO_IDX[r["label"]]
