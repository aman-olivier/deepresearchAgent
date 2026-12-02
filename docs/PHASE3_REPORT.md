# Rapport de fin de Phase 3 — Robustesse

- **Date :** 2026-12-02
- **Statut :** Terminé (`T3.1` à `T3.6`)

## 1. Fait
- **T3.1** : Pile complète dans `src/dra/middleware/stack.py` (`ModelRetryMiddleware`, `ToolRetryMiddleware`, `ModelFallbackMiddleware`, `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`, `SummarizationMiddleware`, `PIIMiddleware` optionnel, `HumanInTheLoopMiddleware` optionnel).
- **T3.2** : `BudgetGuardMiddleware` (`abefore_model` + `before_model` avec `@hook_config(can_jump_to=["end"])`) + plafonds coût/durée/profondeur avec mention explicite des limites dans le rapport partiel.
- **T3.3** : `src/dra/providers/persistence.py` avec `AsyncPostgresSaver` (`autocommit=True`, `row_factory=dict_row`, `setup()`), `LANGGRAPH_STRICT_MSGPACK=true`, et respect d'ADR-002 (aucun checkpointer codé en dur pour LangSmith Deployment).
- **T3.4** : Test de reprise après crash (`tests/resilience/test_crash_recovery.py`) vérifiant que `ainvoke(None, config)` reprend au dernier checkpoint sans ré-exécuter `brief`, `plan`, ni la vague 1.
- **T3.5** : Test d'injection de pannes sur 100 scénarios (`tests/resilience/test_fault_injection.py`) : erreurs 429, timeouts, pages vides et bascule vers fournisseur secondaire.
- **T3.6** : Validation humaine du plan via `interrupt()` et reprise/édition par `Command(resume=...)` testée dans `tests/resilience/test_hitl_plan.py`.

## 2. Mesures
- `ruff format --check`, `ruff check`, `pyright` : **0 erreur**.
- `pytest tests/unit tests/integration tests/resilience -v` : **37/37 tests passés**.
- Taux d'achèvement gracieux sous injection de pannes (100 cas) : **100 %** (cible ≥ 99 %).

## 3. Écarts et risques
- Sans instance PostgreSQL locale active, le comportement `AsyncPostgresSaver` est validé côté typage/contrat et le test de reprise s'appuie sur `MemorySaver` en local ; le test contre PostgreSQL réel est prévu dans le pipeline staging/docker-compose.
