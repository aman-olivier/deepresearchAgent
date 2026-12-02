# Rapport de fin de Phase 6 — Déploiement et exploitation

- **Date :** 2026-12-02
- **Statut :** Terminé (`T6.1` à `T6.6`)

## 1. Fait
- **T6.1** : Cible LangSmith Deployment `Production` documentée (`deploy/DEPLOYMENT.md`), hook d'authentification Agent Server (`src/dra/security/server_auth.py` branché dans `langgraph.json`), et `Dockerfile` multi-stage `uv`.
- **T6.2** : Pipeline `.github/workflows/deploy.yml` (tests + CI gate + build Docker + `dra.scripts.migrate`).
- **T6.3** : Dimensionnement (`N_JOBS_PER_WORKER=5`, timeout 600 s, politique de reprise, taux limites).
- **T6.4** : Évaluateur de SLO et d'alertes (`src/dra/observability/monitoring.py` + `deploy/MONITORING.md`) couvrant budget 80 %, taux d'erreur > 2 %, latence p95 > 1200 s et dérive qualité < 0,90.
- **T6.5** : Runbooks complets (`docs/RUNBOOKS.md`) : pannes LLM/Tavily, saturation Postgres, pic de coût, incident de sécurité, retour arrière.
- **T6.6** : Script Locust (`tests/load/locustfile.py`) et test de charge/chaos asynchrone (`tests/resilience/test_load_and_chaos.py`) simulant `N_JOBS_PER_WORKER=5` avec pannes transitoires injectées.

## 2. Mesures
- `ruff format --check`, `ruff check`, `pyright` : **0 erreur**.
- `pytest -v` (`unit`, `integration`, `resilience`, `adversarial`) : **55/55 tests passés** (incluant 10 runs concurrents sous chaos avec plafond 5 workers).

## 3. Écarts et risques
- Le build réel de l'image `Dockerfile` et `locust` contre staging s'exécutent en CI GitHub Actions (Docker non installé sur le poste Windows local).
