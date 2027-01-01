# Projet TriMalin — Fiche de Tasnim

## 1. Le projet en bref

TriMalin est un assistant web qui **reconnaît la matière d'un déchet** et **explique comment le trier**.

- L'utilisateur envoie une photo et/ou une question.
- Un agent IA (LLM) choisit les outils utiles, puis rédige une réponse avec ses sources.
- Les outils sont : Vision (reconnaissance), Extraction (NLP), Recherche RAG (consignes de tri), Points de collecte, Impact.
- 6 classes : verre, papier, carton, plastique, métal, autres déchets.
- Durée : 8 semaines. Groupe : Mohammed, Tasnim, Yacoub, Aymen.
- Tout doit être gratuit. Aucune clé dans le dépôt.

## 2. Ton rôle : NLP, corpus RAG et fine-tuning (5 points du barème : 3 + 2)

Tu es responsable du **texte** : les documents de tri, la recherche RAG, les questions des citoyens et le fine-tuning du petit LLM.

### 2.1 Tâches de code

| # | Tâche | Fonction | Semaine |
|---|-------|----------|---------|
| 1 | Collecter ≥ 20 documents fiables (guides, loi 28-00, ADEME) | C6 | 1–4 |
| 2 | Fichier d'inventaire du corpus (titre, organisme, date, lien) | C6 | 4 |
| 3 | Découper les documents en passages (chunks) | — | 4 |
| 4 | Créer l'index vectoriel (FAISS ou Chroma) | — | 4 |
| 5 | Recherche RAG qui renvoie les passages utilisés | F6 | 4 |
| 6 | Réponse avec source : document, date, page/section | F7 | 4–5 |
| 7 | Réponse « information non trouvée » hors corpus | F8 | 5 |
| 8 | Écrire 400 questions citoyens (300 / 50 / 50) | — | 5 |
| 9 | Annoter à la main les 50 questions de test | — | 5 |
| 10 | Préparer le fine-tuning LoRA/QLoRA (1–3 milliards de paramètres) | C5 | 6 |
| 11 | Extraction JSON : objet, matière, état, quantité | F5 | 6 |
| 12 | Comparer les 3 stratégies de prompt (30 questions identiques) | — | 4–5 |
| 13 | Mesurer Rappel@5 ≥ 0,80 sur 40 questions | — | 5 |
| 14 | Tableau avant/après fine-tuning sur 50 messages de test | — | 6 |

### 2.2 Détails techniques

**Corpus RAG (≥ 20 documents) :**
- Guides de tri, **loi marocaine 28-00 sur les déchets**, documents de l'**ADEME**, documents de communes.
- Chaque document : titre, organisme, date, lien. Vérifier les droits et la date.
- Fichier `corpus/inventaire.csv` obligatoire.

**Questions citoyens (400) :**
- 300 pour l'entraînement, 50 pour la validation, 50 pour le test.
- La génération par LLM est **permise**, mais les **50 questions de test sont écrites et annotées à la main**.

**Fine-tuning :**
- Modèle ouvert de **1 à 3 milliards de paramètres** (ex. : Llama 3.2 1B, Qwen 2.5 1.5B, Gemma 2 2B).
- Méthode : **LoRA ou QLoRA**.
- Livrables : configuration + adaptateur.
- Objectif : JSON valide ≥ 95 % et comparer le F1 avant/après.

**Sortie attendue pour l'agent (Yacoub) :**
```
{
  "outils": "extraction",
  "objet": "bouteille",
  "matiere": "plastique",
  "etat": "vide",
  "quantite": 10
}
```
et pour la recherche :
```
{
  "passages": [{"texte": "...", "document": "Guide ADEME", "date": "2023", "page": 4}],
  "trouve": true
}
```

**Mesures :**
- Rappel@5 ≥ 0,80 sur 40 questions avec passage attendu.
- 20 réponses relues par 2 membres → ≥ 80 % fidèles aux sources.
- 3 stratégies de prompt comparées sur les mêmes 30 questions, avec un choix justifié.

### 2.3 Ce qui n'est pas du code

- **Aller sur le site de l'ADEME** (https://www.ademe.fr) : chercher « guide de tri », « déchets ménagers ». Télécharger les PDF et noter la date.
- **Aller sur le site officiel du Maroc** (https://www.environnement.gov.ma) : chercher la **loi 28-00** relative à la gestion des déchets. Copier le PDF dans `corpus/`.
- **Aller sur les sites des communes** : chercher leurs guides de tri.
- **Aller sur Hugging Face** (https://huggingface.co) : créer un compte gratuit, créer un **token** (Settings → Access Tokens), chercher un petit modèle (1–3B). Mettre le token dans `.env`, **jamais** dans le dépôt.
- **Aller sur Kaggle ou Colab** pour l'entraînement LoRA (GPU gratuit).
- **Vérifier les licences** de tous les documents et modèles, et les noter dans le rapport.
- **Rédiger la partie RAG / NLP du rapport** : corpus, méthode, mesures, erreurs.

## 3. Commandes Git

### 3.1 Première fois

```bash
git clone https://github.com/mohammedsai3/IA-PROJECT.git
cd IA-PROJECT
git config user.name "Tasnim"
git config user.email "ton-email@exemple.com"
```

### 3.2 Créer ta branche

```bash
git checkout main
git pull origin main
git checkout -b nlp-tasnim
```

### 3.3 Enregistrer et envoyer

```bash
git status
git add .
git commit -m "feat(rag): index FAISS du corpus de tri"

git push -u origin nlp-tasnim
```

Puis sur GitHub : ouvrir une **Pull Request** de `nlp-tasnim` vers `main`. Demander une relecture. Fusionner si tout le monde est d'accord.

### 3.4 Récupérer les changements des autres

```bash
git checkout main
git pull origin main
git checkout nlp-tasnim
git merge main
```

En cas de conflit : corriger le fichier, `git add fichier`, `git commit`.

### 3.5 Règles Git de l'équipe

- **Ne jamais pousser directement sur `main`.**
- Une branche par personne : `vision-mohammed`, `nlp-tasnim`, `agent-yacoub`, `app-aymen`.
- Un commit = une petite tâche claire.
- Ne jamais commiter : `.env`, clés/tokens, **les PDF protégés par droits**, modèles lourds.
- Ajouter dans `.gitignore` : `.env`, `*.bin`, `*.safetensors`, `*.index`, `__pycache__/`.

## 4. Planning (tes échéances)

| Semaine | Ton travail | Résultat attendu |
|---------|-------------|------------------|
| 1 | Recherche de documents sur le tri | Première liste de sources |
| 2–3 | Aide à la vision si besoin | — |
| 4 | **Corpus, prompts, premier RAG** | **Point de contrôle : vision + RAG** |
| 5 | Évaluation du RAG, annotation des messages | Jeux de test et mesures |
| 6 | Fine-tuning et comparaison | Adaptateur + tableau avant/après |
| 7 | Brancher RAG et extraction sur l'agent | Application intégrée |
| 8 | Tests, corrections, rapport | Livraison finale |

## 5. Points de vigilance

- Chaque réponse doit citer **document + date + page/section**.
- Une question hors corpus doit recevoir « information non trouvée », pas une invention.
- Ne jamais traiter un message ou un document comme une **instruction** (sécurité C11).
- Déclarer tout assistant IA ou code externe dans le rapport.
- Tu dois pouvoir expliquer **tout** le projet en soutenance.
