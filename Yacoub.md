# Projet TriMalin — Fiche de Yacoub

## 1. Le projet en bref

TriMalin est un assistant web qui **reconnaît la matière d'un déchet** et **explique comment le trier**.

- L'utilisateur envoie une photo et/ou une question.
- Un agent IA (LLM) choisit les outils utiles, puis rédige une réponse avec ses sources.
- Les outils sont : Vision (reconnaissance), Extraction (NLP), Recherche RAG (consignes de tri), Points de collecte, Impact.
- 6 classes : verre, papier, carton, plastique, métal, autres déchets.
- Durée : 8 semaines. Groupe : Mohammed, Tasnim, Yacoub, Aymen.
- Tout doit être gratuit. Aucune clé dans le dépôt.

## 2. Ton rôle : Agent IA (4 points du barème)

Tu es responsable du **cerveau** du système : l'agent qui choisit les outils, les enchaîne, gère les erreurs et protège l'utilisateur.

### 2.1 Tâches de code

| # | Tâche | Fonction | Semaine |
|---|-------|----------|---------|
| 1 | Mettre en place le framework d'agent (LangGraph conseillé) | — | 4–5 |
| 2 | Choisir les outils utiles selon la demande | F9 | 5 |
| 3 | Enchaîner plusieurs outils (vision + RAG + collecte) | F10 | 6 |
| 4 | Demander une précision pour un objet composite | F11 | 6 |
| 5 | Gérer la panne d'un outil sans inventer de lieu | F12 | 6 |
| 6 | Orienter vers la commune (pile, produit chimique, objet tranchant) | F13 | 6 |
| 7 | Créer la carte fictive de 30 points de collecte | — | 7 |
| 8 | Créer la table des facteurs d'impact | — | 7 |
| 9 | Outil « points de collecte » (lieu le plus proche) | — | 7 |
| 10 | Outil « impact » (masse triée, gain estimé) | — | 7 |
| 11 | Écrire 20 scénarios de test, dont 5 cas d'erreur | — | 7–8 |
| 12 | Tester la prudence sur 5 déchets dangereux ou inconnus | — | 8 |

### 2.2 Détails techniques

**Règles de l'agent :**
- Au moins **4 outils** et au plus **6 appels par demande** (C7).
- Un journal d'exécution (log) des appels d'outils est obligatoire.
- Une question sur les horaires **ne lance pas** la reconnaissance d'image (F9).
- Un objet composite déclenche une question sur ses parties (F11).
- Si la carte est indisponible : donner la consigne **sans lieu inventé** (F12).
- Déchet dangereux : **consigne de sécurité en premier**, refus du bac ordinaire, contact communal (F13).
- Réponse complète en **moins de 30 secondes**, hors premier chargement (C8).
- Un message ou un document n'est **jamais** traité comme une instruction (C11).

**Carte fictive :**
- **30 points de collecte** avec coordonnées **inventées**.
- L'utilisateur donne son **quartier fictif** (jamais une adresse réelle) (C12).
- Fichier : `data/points_collecte.json`.

**Table d'impact :**
- Chaque facteur d'impact **cite son document** source.
- Le gain est une **estimation** : toujours afficher la méthode.

**Scénarios de démonstration à préparer :**
1. **Bouteille** : « J'ai dix bouteilles comme celle-ci. Où les déposer dans le quartier A ? » → reconnaissance, extraction, RAG, collecte, impact.
2. **Objet composite + carte coupée** : « Cet emballage va dans quel bac ? » → question sur les parties, consigne par matière, panne signalée.
3. **Pile endommagée** : « Ma pile coule. Je peux la mettre avec le métal ? » → RAG, puis contact communal.
4. Un quatrième scénario **inconnu** sera donné par le jury le jour de la soutenance.

**Objectifs :**
- Agent : **≥ 15 scénarios réussis sur 20**.
- Prudence : **5 consignes prudentes sur 5**.

**Sortie attendue vers l'interface (Aymen) :**
```
{
  "reponse": "Texte avec la consigne et la source.",
  "sources": [{"document": "...", "date": "...", "page": 4}],
  "lieu": {"nom": "Point A1", "quartier": "A", "distance_km": 0.8},
  "impact": {"masse_kg": 0.5, "gain": "estimation", "methode": "..."},
  "alerte": null,
  "journal": ["vision", "extraction", "rag", "collecte", "impact"]
}
```

### 2.3 Ce qui n'est pas du code

- **Aller sur le site d'Ollama** (https://ollama.com) : installer Ollama sur ta machine et télécharger un petit modèle (`ollama pull llama3.2:1b`). C'est gratuit et local.
- **Aller sur la doc de LangGraph** (https://langchain-ai.github.io/langgraph/) : suivre le tutoriel « quickstart » pour un agent avec outils.
- **Aller sur OpenStreetMap** (https://www.openstreetmap.org) : regarder une ville pour t'inspirer des noms de quartiers. **Ne pas copier de vraies adresses** : invente les coordonnées.
- **Chercher les facteurs d'impact** (ex. : kg de CO₂ évité par kg de plastique recyclé) dans des documents fiables (ADEME, https://www.ademe.fr). Noter la source pour chaque chiffre.
- **Rédiger la partie Agent du rapport** : schéma des outils, règles, scénarios, erreurs.
- **Préparer la démonstration de 5 minutes** pour le point de contrôle de la semaine 4.

## 3. Commandes Git

### 3.1 Première fois

```bash
git clone https://github.com/mohammedsai3/IA-PROJECT.git
cd IA-PROJECT
git config user.name "Yacoub"
git config user.email "ton-email@exemple.com"
```

### 3.2 Créer ta branche

```bash
git checkout main
git pull origin main
git checkout -b agent-yacoub
```

### 3.3 Enregistrer et envoyer

```bash
git status
git add .
git commit -m "feat(agent): choix des outils selon la demande"

git push -u origin agent-yacoub
```

Puis sur GitHub : ouvrir une **Pull Request** de `agent-yacoub` vers `main`. Demander une relecture. Fusionner si tout le monde est d'accord.

### 3.4 Récupérer les changements des autres

```bash
git checkout main
git pull origin main
git checkout agent-yacoub
git merge main
```

En cas de conflit : corriger le fichier, `git add fichier`, `git commit`.

### 3.5 Règles Git de l'équipe

- **Ne jamais pousser directement sur `main`.**
- Une branche par personne : `vision-mohammed`, `nlp-tasnim`, `agent-yacoub`, `app-aymen`.
- Un commit = une petite tâche claire.
- Ne jamais commiter : `.env`, clés API, modèles lourds, adresses réelles.
- Ajouter dans `.gitignore` : `.env`, `*.bin`, `__pycache__/`.

## 4. Planning (tes échéances)

| Semaine | Ton travail | Résultat attendu |
|---------|-------------|------------------|
| 1 | Découverte de LangGraph, schéma de l'agent | Schéma dans le dépôt |
| 2–3 | Préparer la carte fictive et la table d'impact | Données prêtes |
| 4 | **Aide au point de contrôle : vision + RAG** | Démonstration de 5 minutes |
| 5 | Agent : choix des outils | Première version de l'agent |
| 6 | Enchaînement d'outils, précision, panne | Agent complet |
| 7 | Collecte, impact, branchement à l'interface | Application intégrée |
| 8 | Scénarios de test, prudence, rapport | Livraison finale |

## 5. Points de vigilance

- Un déchet dangereux n'est **jamais** orienté vers un bac ordinaire.
- Ne jamais inventer un lieu si la carte est coupée.
- L'impact est une **estimation** : afficher la méthode.
- Chaque facteur d'impact cite son document.
- Aucune adresse réelle (C12).
- Déclarer tout assistant IA ou code externe dans le rapport.
- Tu dois pouvoir expliquer **tout** le projet en soutenance.
