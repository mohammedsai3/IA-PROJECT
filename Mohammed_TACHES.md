# Mohammed — Ce que j'ai à faire (guide complet)

## A. Le code est déjà écrit

Les fichiers suivants sont dans le dépôt :

| Fichier | Rôle |
|---|---|
| `vision/config.py` | classes, graine, seuil de doute, chemins |
| `vision/data.py` | lecture TrashNet, augmentation, découpage sans fuite (C4) |
| `vision/models.py` | CNN from scratch + ResNet18 / EfficientNet pré-entraîné (C3) |
| `vision/train.py` | entraînement, sauvegarde du meilleur modèle |
| `vision/evaluate.py` | test TrashNet, analyse des erreurs, test du doute (F4) |
| `vision/gradcam.py` | Grad-CAM (F3) |
| `vision/predict.py` | top 3, score, doute, Grad-CAM (F1 à F4) |
| `vision/metrics.py` | matrice de confusion, F1 macro |
| `scripts/prepare_data.py` | découpage stratifié + contrôle des doublons |
| `scripts/taco_crop.py` | recadrage de 100 objets TACO |
| `scripts/compare_models.py` | tableau comparatif (C3) |
| `tests/test_vision.py` | 10 tests automatiques |

## B. Étapes pour lancer le code

### B1. Installer l'environnement (dans le dossier du dépôt)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Sous Git Bash : `source .venv/Scripts/activate`

### B2. Mettre TrashNet dans `data/trashnet/`

Le dossier doit contenir 6 sous-dossiers : `glass`, `paper`, `cardboard`, `plastic`, `metal`, `trash`.

### B3. Créer le découpage (semaine 1–2)

```bash
python scripts/prepare_data.py --source data/trashnet
```

Vérifie : `fuites = 0`. Le résultat est `data/splits/split.json`.

### B4. Entraîner le CNN from scratch (semaine 2)

```bash
python -m vision.train --model cnn --epochs 30 --scheduler cosine --label-smoothing 0.1
```

### B5. Entraîner le modèle pré-entraîné (semaine 3)

```bash
python -m vision.train --model resnet18 --epochs 10 --lr 0.0001
```

### B6. Mettre tes 20 images « doute » dans `data/doute/`

### B7. Évaluer les deux modèles (semaine 3–4)

```bash
python -m vision.evaluate --checkpoint models/cnn.pth --doute-dir data/doute
python -m vision.evaluate --checkpoint models/resnet18.pth --doute-dir data/doute
python scripts/compare_models.py
```

Résultats : `results/eval_cnn.json`, `results/eval_resnet18.json`, `results/comparaison.md`.

### B8. Tester une image à la main

```bash
python -c "from vision.models import load_checkpoint; from vision.predict import predict_image; m,_=load_checkpoint('models/resnet18.pth'); print(predict_image('data/doute/exemple.jpg', m, gradcam_out='results/gradcam.jpg'))"
```

### B9. Lancer les tests

```bash
pytest tests/test_vision.py -q
```

### B10. Recadrer TACO (semaine 3)

```bash
python scripts/taco_crop.py --annotations data/taco/annotations.json --images data/taco/images --out data/taco_crops --limit 100
```

Puis vérifier `data/taco_crops/manifest.csv`.

## C. Ce que tu dois faire hors code (étapes sur les sites)

### C1. Télécharger TrashNet
1. Va sur https://www.kaggle.com
2. Crée un compte gratuit (ou connecte-toi).
3. Cherche « TrashNet ».
4. Télécharge le dossier `dataset-resized` (ou `dataset-original`).
5. Mets les 6 sous-dossiers dans `data/trashnet/`.
6. Note : la licence annoncée est MIT, à confirmer dans le dépôt d'origine.

### C2. GPU gratuit pour l'entraînement (C2)
- **Option Kaggle** : https://www.kaggle.com → Create → New Notebook → Settings → Accélérer avec GPU → uploader le dossier `vision/` ou cloner le dépôt.
- **Option Colab** : https://colab.research.google.com → New notebook → Exécution → Modifier le type d'exécution → T4 GPU.
- **Note la durée d'exécution** : elle est écrite dans `results/history_*.json` (champ `duration_s`).

### C3. Télécharger TACO
Si https://tacodataset.org ne marche pas (site inaccessible), prends une copie de TACO :
1. **Option 1 (recommandée), Kaggle** : https://www.kaggle.com/datasets/mattzhou/taco-coco → bouton Download (compte Kaggle gratuit).
2. **Option 2, Hugging Face** : https://huggingface.co/datasets/Zesky665/TACO → fichier `COCO_format.zip` (2,99 Go) → bouton Download (pas besoin de compte).
3. **Option 3 (secours, annotations seules)** : https://github.com/pedropro/TACO/tree/master/data → `annotations.json`.
4. Décompresse le zip.
5. Rangement attendu :
   ```
   data/taco/annotations.json
   data/taco/images/batch_1/000062.JPG
   data/taco/images/batch_2/...
   ```
   Crée `data/taco/images/`, mets les dossiers `batch_*` dedans, et `annotations.json` dans `data/taco/`.
6. Lis la licence (dépôt d'origine : CC BY 4.0 ; chaque image a sa propre licence dans `annotations.json`). Note-la dans le rapport.

### C4. Constituer les 20 images « doute »
Prends 20 photos avec ton téléphone ou depuis le web :
- 7 images floues,
- 7 images hors sujet (pas un déchet),
- 6 images avec plusieurs objets.
Nomme-les `doute_01.jpg` … `doute_20.jpg`, mets-les dans `data/doute/`.
Vérifie qu'aucune personne ou adresse n'est visible (C12).

### C5. Vérifier la licence
- TrashNet : MIT (à confirmer).
- TACO : CC BY 4.0 (dépôt d'origine) ; licence de chaque image dans `annotations.json`.
- Noter les deux licences dans le rapport.

## D. Partie rapport (semaine 8)

Écrire 4 à 6 pages pour ta partie :
1. Jeu de données (TrashNet, TACO, images doute) + licences.
2. Découpage stratifié et contrôle des doublons (C4).
3. CNN from scratch : architecture, augmentation, résultats.
4. Modèle pré-entraîné : choix, résultats.
5. Tableau comparatif (copier `results/comparaison.md`).
6. Grad-CAM : explication et figure.
7. Signalement du doute : seuil choisi sur la validation, résultat sur 20 images.
8. **Analyse d'au moins 10 erreurs** (liste dans `results/eval_*.json`), surtout verre ↔ plastique transparent.

## E. Commandes Git

```bash
git checkout main
git pull origin main
git checkout -b vision-mohammed

git add vision scripts tests requirements.txt .gitignore Mohammed.md Mohammed_TACHES.md
git commit -m "feat(vision): CNN, modele pre-entraine, Grad-CAM, doute, tests"
git push -u origin vision-mohammed
```

Ensuite : Pull Request sur GitHub vers `main`.

## F. Points de vigilance

- Le seuil de doute et les modèles ne se règlent **jamais** sur le jeu de test.
- Une image vue d'un même objet reste dans le même ensemble (C4).
- Objectifs : F1 macro ≥ 0,60 (CNN), ≥ 0,85 (pré-entraîné), ≥ 14/20 images doute signalées.
- Ne pas commiter les modèles `.pth` ni les données (déjà dans `.gitignore`).
- Tu dois pouvoir expliquer tout le projet en soutenance.
