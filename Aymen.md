# Projet TriMalin — Fiche de Aymen

## 1. Le projet en bref

TriMalin est un assistant web qui **reconnaît la matière d'un déchet** et **explique comment le trier**.

- L'utilisateur envoie une photo et/ou une question.
- Un agent IA (LLM) choisit les outils utiles, puis rédige une réponse avec ses sources.
- Les outils sont : Vision (reconnaissance), Extraction (NLP), Recherche RAG (consignes de tri), Points de collecte, Impact.
- 6 classes : verre, papier, carton, plastique, métal, autres déchets.
- Durée : 8 semaines. Groupe : Mohammed, Tasnim, Yacoub, Aymen.
- Tout doit être gratuit. Aucune clé dans le dépôt.

## 2. Ton rôle : Application, intégration et qualité (3 points du barème : 2 + rapport 1)

Tu es responsable de **ce que l'utilisateur voit** : l'interface, le bilan PDF, le journal, les tests, le README et le rapport.

### 2.1 Tâches de code

| # | Tâche | Fonction | Semaine |
|---|-------|----------|---------|
| 1 | Interface web (Streamlit ou Gradio) : image, question, réponse | — | 5–7 |
| 2 | Mémoire de session : plusieurs déchets dans la même session | F14 | 7 |
| 3 | Bilan de tri en PDF : objets, consignes, lieux, impact, sources | F15 | 7 |
| 4 | Journal des outils affiché dans l'interface | F16 | 7 |
| 5 | Correction d'une classe par l'agent communal | F16 | 7 |
| 6 | Brancher l'agent (Yacoub) et la vision (Mohammed) | — | 7 |
| 7 | Écrire ≥ 8 tests automatisés | C10 | 7–8 |
| 8 | README d'installation (5 commandes au plus) | C9 | 8 |
| 9 | Vérifier la performance (< 30 s sur 10 demandes) | C8 | 8 |
| 10 | Vérifier la sécurité (pas de clé, test d'injection) | C11 | 8 |
| 11 | Vérifier la vie privée (photos supprimables, quartier fictif) | C12 | 8 |
| 12 | Graine fixée et dépendances versionnées | C9 | 8 |
| 13 | Rédiger le rapport de 15–20 pages et la vidéo de 3 minutes | — | 7–8 |

### 2.2 Détails techniques

**Interface :**
- Champs : photo, question, réponse, journal des outils.
- Afficher les **sources** de chaque réponse (document, date, page).
- Afficher la **carte Grad-CAM** à côté de l'image.
- Afficher l'**estimation d'impact** avec sa méthode.
- Un bouton pour **supprimer les photos** (C12).
- Un mode **agent communal** : voir les erreurs et corriger une classe.

**Bilan PDF (F15) :**
- Objets, consignes, lieux, impact estimé, sources.
- Doit se télécharger depuis l'interface.

**Tests (C10) :**
- Au moins **8 tests automatisés** (pytest).
- Exemples : format d'image refusé, question hors corpus, panne de carte, objet composite, déchet dangereux, bilan PDF, mémoire de session, JSON d'extraction.

**Reproductibilité (C9) :**
- `requirements.txt` avec versions fixées.
- `random.seed`, `torch.manual_seed` fixés.
- Installation en **5 commandes au plus** depuis un dossier vide.

**Livrables :**
- Le dépôt Git avec le code, les tests et le README.
- Le rapport de 15–20 pages, avec la **contribution de chaque membre**.
- La vidéo de démonstration de **3 minutes**.

### 2.3 Ce qui n'est pas du code

- **Aller sur le site de Streamlit** (https://streamlit.io) ou **Gradio** (https://www.gradio.app) : lire le « quickstart » pour lancer une première page.
- **Aller sur la doc de ReportLab** (https://docs.reportlab.com) ou **FPDF** (https://pyfpdf.readthedocs.io) pour générer le PDF.
- **Créer le dépôt Git** (déjà fait par Mohammed) : vérifier les droits d'accès des 4 membres (Settings → Collaborators).
- **Créer un tableau Trello ou Notion** pour suivre les tâches des 4 membres.
- **Organiser une réunion hebdomadaire** de 30 minutes pour la revue croisée.
- **Rédiger le rapport** : contexte, architecture, choix, résultats, **analyse d'au moins 10 erreurs** (vision, RAG, agent), limites, licences, déclaration des outils IA utilisés.
- **Enregistrer la vidéo de 3 minutes** avec un téléphone ou OBS (https://obsproject.com) : montrer les 3 scénarios de démonstration.
- **Préparer la soutenance** : présentation de 10 minutes, démonstration de 8 minutes, questions de 12 minutes.
- **Vérifier les licences** des données, modèles et documents : elles doivent apparaître dans le rapport.

## 3. Commandes Git

### 3.1 Première fois

```bash
git clone https://github.com/mohammedsai3/IA-PROJECT.git
cd IA-PROJECT
git config user.name "Aymen"
git config user.email "ton-email@exemple.com"
```

### 3.2 Créer ta branche

```bash
git checkout main
git pull origin main
git checkout -b app-aymen
```

### 3.3 Enregistrer et envoyer

```bash
git status
git add .
git commit -m "feat(app): interface Streamlit avec journal des outils"

git push -u origin app-aymen
```

Puis sur GitHub : ouvrir une **Pull Request** de `app-aymen` vers `main`. Demander une relecture. Fusionner si tout le monde est d'accord.

### 3.4 Récupérer les changements des autres

```bash
git checkout main
git pull origin main
git checkout app-aymen
git merge main
```

En cas de conflit : corriger le fichier, `git add fichier`, `git commit`.

### 3.5 Règles Git de l'équipe

- **Ne jamais pousser directement sur `main`.**
- Une branche par personne : `vision-mohammed`, `nlp-tasnim`, `agent-yacoub`, `app-aymen`.
- Un commit = une petite tâche claire.
- Ne jamais commiter : `.env`, clés API, modèles lourds, photos personnelles.
- Ajouter dans `.gitignore` : `.env`, `*.bin`, `*.pth`, `__pycache__/`, `uploads/`.

## 4. Planning (tes échéances)

| Semaine | Ton travail | Résultat attendu |
|---------|-------------|------------------|
| 1 | Dépôt Git, README vide, suivi des tâches | Note de cadrage + dépôt Git |
| 2–3 | Maquette de l'interface | Maquette validée |
| 4 | **Aide au point de contrôle : vision + RAG** | Démonstration de 5 minutes |
| 5 | Première interface qui appelle la vision | Interface qui marche |
| 6 | Interface qui appelle le RAG et l'agent | — |
| 7 | Bilan PDF, journal, mémoire, agent communal | Application intégrée |
| 8 | Tests, README, rapport, vidéo, soutenance | Livraison finale |

## 5. Points de vigilance

- Aucune clé dans le dépôt (C11).
- Un message ou document n'est jamais traité comme une instruction.
- Aucune adresse réelle (C12), et les photos doivent être supprimables.
- Le rapport doit contenir la contribution de chaque membre.
- Un code que l'étudiant ne sait pas expliquer ne rapporte pas de points individuels.
- Déclarer tout assistant IA ou code externe dans le rapport.
- Tu dois pouvoir expliquer **tout** le projet en soutenance.
