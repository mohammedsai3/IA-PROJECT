# Projet TriMalin — Fiche de Mohammed

## 1. Le projet en bref

TriMalin est un assistant web qui **reconnaît la matière d'un déchet** et **explique comment le trier**.

- L'utilisateur envoie une photo et/ou une question.
- Un agent IA (LLM) choisit les outils utiles, puis rédige une réponse avec ses sources.
- Les outils sont : Vision (reconnaissance), Extraction (NLP), Recherche RAG (consignes de tri), Points de collecte, Impact.
- 6 classes : verre, papier, carton, plastique, métal, autres déchets.
- Durée : 8 semaines. Groupe : Mohammed, Tasnim, Yacoub, Aymen.
- PyTorch est **obligatoire** pour la vision.
- Tout doit être gratuit. Aucune clé dans le dépôt.

## 2. Ton rôle : Vision et deep learning (4 points du barème)

Tu es responsable de tout ce qui concerne l'image : les données, les deux modèles, Grad-CAM et le signalement du doute.

### 2.1 Tâches de code

| # | Tâche | Fonction | Semaine |
|---|-------|----------|---------|
| 1 | Télécharger TrashNet, vérifier la licence MIT | — | 1 |
| 2 | Script de découpage stratifié + contrôle des doublons | C4 | 1–2 |
| 3 | CNN from scratch avec augmentation d'images | F1, F2 | 2 |
| 4 | Modèle pré-entraîné (ResNet, EfficientNet…) en PyTorch | F1, F2 | 3 |
| 5 | Tableau comparatif des deux modèles | C3 | 3 |
| 6 | Grad-CAM superposée à l'image | F3 | 3 |
| 7 | Signalement du doute sous le seuil de confiance | F4 | 3 |
| 8 | Test externe sur 100 objets TACO recadrés | — | 3 |
| 9 | 20 images « doute » (hors sujet, floues, plusieurs objets) | — | 3–4 |
| 10 | Analyse des erreurs, surtout verre / plastique transparent | — | 4 |

### 2.2 Détails techniques

**Données :**
- TrashNet : 2 527 images, 6 classes. Petit jeu → **augmentation obligatoire** (rotation, zoom, miroir, luminosité).
- TACO : recadrer **au moins 100 objets** et faire la correspondance des classes. Licence à vérifier.
- 20 images « doute » : à constituer par toi-même (photos perso ou web).
- Séparation stratifiée : les vues d'un même objet restent **dans le même ensemble** (train ou test, jamais les deux).
- Le jeu de test ne sert **jamais** au réglage ni au choix du seuil.

**Modèles :**
- CNN from scratch → objectif **F1 macro ≥ 0,60**.
- Modèle pré-entraîné → objectif **F1 macro ≥ 0,85**.
- Grad-CAM : carte de chaleur superposée à l'image analysée.
- Seuil de doute : si la confiance est basse, demander une vue du logo ou de la matière.
- Objectif doute : **≥ 14 images signalées sur 20**.

**Sortie attendue pour l'agent (Yacoub) :**
```
{
  "matiere": "plastique",
  "confiance": 0.92,
  "top3": [["plastique", 0.92], ["verre", 0.05], ["metal", 0.03]],
  "gradcam": "chemin/vers/image.png",
  "doute": false
}
```

**Livrables :**
- Notebooks d'entraînement et d'évaluation **exécutés**.
- Modèles entraînés ou lien de téléchargement.
- Les jeux de test et les résultats bruts.

### 2.3 Ce qui n'est pas du code

- **Aller sur Kaggle** (https://www.kaggle.com) : chercher « TrashNet », télécharger le jeu. Créer un compte gratuit. Utiliser le GPU gratuit pour l'entraînement (C2 : noter la durée d'exécution).
- **Aller sur Google Colab** (https://colab.research.google.com) si Kaggle est lent. GPU gratuit aussi.
- **Télécharger TACO** : si https://tacodataset.org ne marche pas, utilise https://www.kaggle.com/datasets/mattzhou/taco-coco ou https://huggingface.co/datasets/Zesky665/TACO (`COCO_format.zip`). Lire la licence, mettre `annotations.json` dans `data/taco/` et les images dans `data/taco/images/`, puis choisir 100 objets.
- **Lire la licence MIT de TrashNet** dans le dépôt d'origine et la noter dans le rapport.
- **Prendre 20 photos** avec ton téléphone pour les images « doute » (floues, hors sujet, plusieurs objets). Aucune donnée personnelle visible.
- **Rédiger la partie Vision du rapport** : choix des modèles, tableau comparatif, analyse d'au moins 10 erreurs, limites.

## 3. Commandes Git

### 3.1 Première fois (cloner le dépôt)

```bash
git clone https://github.com/mohammedsai3/IA-PROJECT.git
cd IA-PROJECT
git config user.name "Mohammed"
git config user.email "ton-email@exemple.com"
```

### 3.2 Créer ta branche et travailler

```bash
# Toujours partir de main à jour
git checkout main
git pull origin main

# Créer ta branche
git checkout -b vision-mohammed

# Voir ce qui a changé
git status
git diff
```

### 3.3 Enregistrer et envoyer ton travail

```bash
git add .
git commit -m "feat(vision): CNN from scratch avec augmentation"

# Envoyer ta branche
git push -u origin vision-mohammed
```

Ensuite, sur GitHub : ouvrir une **Pull Request** de `vision-mohammed` vers `main`. Demander à un camarade de relire. Fusionner seulement si tout le monde est d'accord.

### 3.4 Récupérer le travail des autres

```bash
git checkout main
git pull origin main
git checkout vision-mohammed
git merge main
```

Si un conflit apparaît : ouvrir le fichier, garder la bonne partie, puis `git add fichier` et `git commit`.

### 3.5 Règles Git de l'équipe

- **Ne jamais pousser directement sur `main`.**
- Une branche par personne : `vision-mohammed`, `nlp-tasnim`, `agent-yacoub`, `app-aymen`.
- Un commit = une petite tâche claire.
- Ne jamais commiter : `.env`, clés API, modèles lourds (> 100 Mo), données personnelles.
- Ajouter dans `.gitignore` : `*.pth`, `*.pt`, `*.bin`, `.env`, `__pycache__/`.

## 4. Planning (tes échéances)

| Semaine | Ton travail | Résultat attendu |
|---------|-------------|------------------|
| 1 | Cadrage, exploration TrashNet, découpage | Note de cadrage + dépôt Git |
| 2 | CNN from scratch + augmentation | Notebook + premiers résultats |
| 3 | Modèle pré-entraîné, Grad-CAM, TACO | Modèle + analyse des erreurs |
| 4 | **Point de contrôle : vision + premier RAG** | Démonstration de 5 minutes |
| 5 | Jeux de test du doute, aide à l'annotation | Jeux de test prêts |
| 6 | Aide au fine-tuning du LLM | — |
| 7 | Brancher ton modèle sur l'agent | Application intégrée |
| 8 | Tests, corrections, rapport | Livraison finale |

## 5. Points de vigilance

- Attention aux **confusions verre / plastique transparent** : le rapport doit les étudier.
- Un déchet dangereux n'est **jamais** envoyé vers un bac ordinaire.
- Déclarer tout assistant IA ou code externe dans le rapport.
- Tu dois pouvoir expliquer **tout** le projet en soutenance, pas seulement ta partie.
