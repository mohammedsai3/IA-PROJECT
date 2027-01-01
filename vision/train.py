"""Entraînement du CNN from scratch ou du modèle pré-entraîné.

Exemples :
    python -m vision.train --model cnn --epochs 15
    python -m vision.train --model resnet18 --epochs 10
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from vision import config
from vision.data import TrashDataset, get_transforms, load_split
from vision.metrics import accuracy, confusion_matrix, macro_f1
from vision.models import build_model, save_checkpoint


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_epoch(model, loader, criterion, device, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    y_true, y_pred = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(training):
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * len(y)
        y_true.extend(y.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())

    cm = confusion_matrix(y_true, y_pred, len(config.CLASSES))
    f1, _ = macro_f1(cm)
    return {
        "loss": total_loss / max(1, len(y_true)),
        "macro_f1": f1,
        "accuracy": accuracy(cm),
    }


def main():
    parser = argparse.ArgumentParser(description="Entraînement du modèle de vision TriMalin")
    parser.add_argument("--model", choices=["cnn", "resnet18", "efficientnet_b0"], default="cnn")
    parser.add_argument("--split", default=str(config.SPLIT_DIR / "split.json"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--scheduler", choices=["none", "cosine"], default="none")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = pick_device()
    print(f"Modèle={args.model} | device={device} | seed={args.seed}")

    split = load_split(args.split)
    train_records = split["train"]
    val_records = split["val"] or split["test"]
    if not train_records or not val_records:
        raise SystemExit("Split vide : lancer d'abord scripts/prepare_data.py")

    train_ds = TrashDataset(train_records, get_transforms(True))
    val_ds = TrashDataset(val_records, get_transforms(False))
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, generator=generator,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
    )

    pretrained = not args.no_pretrained
    model = build_model(args.model, num_classes=len(config.CLASSES), pretrained=pretrained).to(device)
    lr = args.lr if args.lr is not None else (1e-3 if args.model == "cnn" else 1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        if args.scheduler == "cosine" else None
    )

    out_path = Path(args.out) if args.out else config.MODELS_DIR / f"{args.model}.pth"
    history_path = config.RESULTS_DIR / f"history_{args.model}.json"
    history = []
    best_f1 = -1.0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        train_m = run_epoch(model, train_loader, criterion, device, optimizer)
        val_m = run_epoch(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        row = {"epoch": epoch, "train": train_m, "val": val_m}
        history.append(row)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train loss={train_m['loss']:.3f} f1={train_m['macro_f1']:.3f} | "
            f"val loss={val_m['loss']:.3f} f1={val_m['macro_f1']:.3f}"
        )
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            save_checkpoint(model, out_path, args.model, extra={
                "seed": args.seed,
                "val_macro_f1": best_f1,
                "epochs": epoch,
                "pretrained": pretrained,
            })

    duration = time.time() - t0
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "seed": args.seed, "duration_s": duration, "history": history},
                  f, ensure_ascii=False, indent=2)
    print(f"Meilleur F1 val = {best_f1:.3f} | modèle : {out_path} | durée : {duration:.0f}s")


if __name__ == "__main__":
    main()
