<div align="center">

# Deep Research Agent

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-0F766E?style=flat-square)](https://github.com/langchain-ai/langgraph)
[![Code Style: Ruff](https://img.shields.io/badge/Style-Ruff-000000?style=flat-square)](https://github.com/astral-sh/ruff)
[![Type Checking: Pyright](https://img.shields.io/badge/Types-Pyright-3178C6?style=flat-square)](https://github.com/microsoft/pyright)

**Assistant de recherche approfondie et d'analyse documentaire privée, conçu pour produire des synthèses vérifiées, sourcées et exportables.**

</div>

---

## Fonctionnalités clés

- **Trois périmètres de recherche** : mode **Web**, mode **Hybride** (Web + base interne) ou mode **Base interne (0 Web)** sans aucune requête sortante sur Internet.
- **Base documentaire privée (RAG local CPU)** : importation de documents (`.pdf`, `.txt`, `.md`, `.csv`, `.json`) organisés par zones, avec indexation locale SQLite FTS5 et lecture séquentielle pour résumés ou recherches sans mots-clés exacts.
- **Pipeline multi-agents vérifié** : cadrage du sujet, planification en axes parallèles, synthèse unifiée et contrôle des affirmations par source.
- **Streaming & contrôle humain (HITL)** : diffusion des réponses en temps réel via Server-Sent Events (SSE), clarification ciblée et validation optionnelle du plan avant exécution.
- **Interface éditoriale & export** : interface web claire/sombre avec gestion des sources et export en **Markdown** ou en **PDF** mis en forme (liens hypertextes cliquables et graphiques vectoriels).

---

## Vue d'ensemble du workflow

```text
Question utilisateur
   │
   ▼
[ Précision & Cadrage ] ──► [ Planification ] ──(Optionnel : Validation humaine)
                                   │
                                   ▼
                     [ Collecte parallèle (Web / Interne) ]
                                   │
                                   ▼
                     [ Rédaction & Vérification des sources ]
                                   │
                                   ▼
                       Rapport structuré (Web / MD / PDF)
```

---

## Prérequis & Installation

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** (recommandé) ou `pip`

1. **Cloner le dépôt**

   ```bash
   git clone https://github.com/aman-olivier/deepresearchAgent.git
   cd deepresearchAgent
   ```

2. **Installer les dépendances**

   ```bash
   uv sync
   ```

3. **Configurer les variables d'environnement**

   ```bash
   cp .env.example .env
   ```

   Complétez `.env` avec vos propres clés d'API (fournisseur LLM et moteur de recherche web si vous utilisez les modes Web/Hybride).

---

## Démarrage rapide

### Lancer l'interface Web et l'API

```bash
uv run uvicorn dra.api.app:create_app --factory --port 8080
```

Ouvrez ensuite `http://127.0.0.1:8080` dans votre navigateur.

### Autres modes d'exécution

- **LangGraph Studio / Dev** :
  ```bash
  uv run langgraph dev --no-browser
  ```
- **Docker Compose** :
  ```bash
  docker compose up --build
  ```

---

## Configuration

Toutes les options sont centralisées dans `.env.example` :

| Catégorie | Rôle |
| --- | --- |
| **Fournisseurs LLM** | Sélection des modèles par rôle et clés d'accès associées |
| **Recherche & RAG** | Choix du moteur web de repli, cache local et base documentaire interne |
| **Budgets & garde-fous** | Plafonds de coût, durée maximale d'exécution et parallélisme |
| **Sécurité & accès** | Activation optionnelle de l'authentification API et durcissement réseau |

---

## Structure du projet

```text
├── src/dra/          # Cœur applicatif : graphe, agents, outils, RAG et API web
├── tests/            # Tests unitaires et d'intégration
├── evals/            # Jeux et scripts d'évaluation
├── deploy/           # Ressources de déploiement
├── .env.example      # Modèle de configuration des variables d'environnement
├── Dockerfile        # Image applicative
└── pyproject.toml    # Dépendances et configuration des outils
```

---

## Vérifications et tests

```bash
uv run ruff check src evals tests
uv run ruff format --check src evals tests
uv run pyright
uv run pytest -q
```
