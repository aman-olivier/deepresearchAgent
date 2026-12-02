# Déploiement et dimensionnement — Deep Research Agent (T6.1 / T6.2 / T6.3)

## 1. Cible principale : LangSmith Deployment (ADR-002)
- **Type recommandé pour la production :** `Production` (haute disponibilité, disque autoscaling, sauvegardes automatiques, jusqu'à 10 réplicas).
  > ⚠️ Le type de déploiement (`Development` vs `Production`) est **immuable** après création dans LangSmith.
- **Configuration graphe :** `langgraph.json` référence `./src/dra/graph.py:graph` sans checkpointer/store instanciés en dur (injectés par Agent Server) et `./src/dra/security/server_auth.py:auth` pour l'authentification.
- **Environnements :** `dev` (`langgraph dev`), `staging` (déploiement dédié lié à la branche `staging` ou tag `v*-rc`), `prod` (branche `main` / tag release).

## 2. Dimensionnement et concurrence (T6.3)
Chaque run lance jusqu'à `DRA_MAX_PARALLEL_RESEARCHERS=3` chercheurs en parallèle sur 1 à 2 vagues (~60–175 s, consommation I/O réseau dominante).

| Paramètre | Staging | Production | Remarques |
| --- | --- | --- | --- |
| `N_JOBS_PER_WORKER` | `3` | `5` | Nombre max de runs concurrents par worker Agent Server |
| Réplicas | `1` | `2` à `10` (autoscale) | Jusqu'à 50 runs concurrents à 10 réplicas |
| Timeout run long | `600 s` | `600 s` | Plafond dur `DRA_MAX_DURATION_SECONDS` |
| Rate limit client | `30 req / 60s` | `60 req / 60s` | `DRA_RATE_LIMIT_REQUESTS` |
| Politique de reprise | Manuelle / `Thread` | Relance sur checkpoint | Reprise sans ré-exécuter les vagues terminées |

## 3. Alternative self-host (secours / CI)
1. Démarrer PostgreSQL + Redis : `docker compose up -d`
2. Exécuter les migrations : `uv run python -m dra.scripts.migrate`
3. Construire et lancer le conteneur : `docker build -t dra:latest .`

## 4. Retour arrière (Rollback)
- **LangSmith Deployment :** redéployer la révision précédente dans LangSmith Control Plane (les checkpoints Postgres restent compatibles via `ResearchState` additif).
- **Self-host :** basculer le tag d'image Docker précédent (`docker pull dra:<previous_sha>`).
