# Rapport de fin de Phase 1 — Fondations

- **Date :** 2026-12-02
- **Statut :** Terminé (`T1.1` à `T1.5`)

## 1. Fait
- **T1.1** : Squelette complet du dépôt (`src/dra/{nodes,agents,tools,middleware,prompts,providers,security,observability}`, `tests/{unit,integration,adversarial,resilience}`, `docs/`), `.pre-commit-config.yaml`, `langgraph-cli[inmem]==0.4.44`.
- **T1.2** : Configuration typée `Settings` (`pydantic-settings`) dans `src/dra/config.py` avec surcharge par run (`Settings.from_runnable_config`) et tests unitaires.
- **T1.3** : Logs structurés avec corrélation (`run_id`, `thread_id`) dans `src/dra/observability/logging.py` et configuration LangSmith (tags, metadata, `git_sha`) dans `src/dra/observability/tracing.py`.
- **T1.4** : `docker-compose.yml` (`pgvector/pgvector:pg16` + `redis:7-alpine`), `Makefile` (`lint`, `typecheck`, `test`, `ci`, `dev`), workflow CI `.github/workflows/ci.yml`.
- **T1.5** : `langgraph.json` pointant vers `./src/dra/graph.py:graph` (sans checkpointer/store codés en dur pour compatibilité LangSmith Deployment).

## 2. Mesures
- `ruff check`, `ruff format --check`, `pyright` : **0 erreur, 0 avertissement**.
- `pytest tests/unit -v` : **12/12 tests passés**.
- `langgraph dev --port 2025` : démarrage OK (`langgraph-api==0.17.9`), `/ok -> 200`, `/runs/wait -> 200`, trace visible dans LangSmith (`deep-research-agent`).

## 3. Écarts et risques
- `structlog` a été borné à `<26` (`25.5.0`) pour compatibilité avec `langgraph-api` (documenté dans `ADR-000`).
- Docker n'est pas installé sur ce poste Windows : `docker-compose.yml` est prêt pour la CI / serveurs cibles mais non démarré localement ; la cible retenue est **LangSmith Deployment** (`ADR-002`).
