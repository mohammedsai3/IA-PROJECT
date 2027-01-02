"""Constantes partagées du module vision."""

from pathlib import Path

# Les 6 classes du projet, dans un ordre fixe.
CLASSES = ["verre", "papier", "carton", "plastique", "metal", "autres"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}

# Correspondance entre les dossiers de TrashNet et nos classes.
TRASHNET_TO_CLASS = {
    "glass": "verre",
    "paper": "papier",
    "cardboard": "carton",
    "plastic": "plastique",
    "metal": "metal",
    "trash": "autres",
}

SEED = 42
IMG_SIZE = 224

# Normalisation ImageNet (obligatoire pour le modèle pré-entraîné).
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Seuil de doute (F4). Choisi sur la validation, JAMAIS sur le jeu de test.
DOUBT_THRESHOLD = 0.60

# Part des images de validation refusées (doute) pour calibrer les seuils par modèle.
# 0.20 = 20 % des images de validation partent en doute.
DOUBT_CALIBRATION_RATE = 0.20
# Taux par modèle : le CNN (modèle faible) refuse plus d'images pour signaler plus de doutes.
# CNN : 40 % (à 20 % il ne signalait que 8/20 photos doute, objectif 14).
DOUBT_CALIBRATION_RATE_BY_MODEL = {"cnn": 0.40, "resnet18": 0.20}
DOUBT_MESSAGE = "Confiance faible : montrez une vue du logo ou de la matière."

# Objectifs du cahier des charges.
TARGET_F1_CNN = 0.60
TARGET_F1_PRETRAINED = 0.85
TARGET_DOUTE_SIGNALEES = 14  # sur 20 images

# Tailles et formats acceptés (F1).
MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Chemins par défaut (relatifs à la racine du dépôt).
DATA_DIR = Path("data/trashnet")
SPLIT_DIR = Path("data/splits")
DOUBT_DIR = Path("data/doute")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
