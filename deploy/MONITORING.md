# Observabilité et alertes de production (T6.4)

## Tableaux de bord LangSmith
1. **Latence & débit** : médiane (< 10 min) et p95 (< 20 min) par nœud (`clarify`, `research_wave`, `write`, `verify`).
2. **Coûts & tokens** : coût moyen par run, coût par `user_id` / `thread_id`, répartition `input_tokens` / `output_tokens` par rôle (`strong`, `medium`, `economy`).
3. **Fiabilité** : taux d'erreur (< 1 % cible, alerte à 2 %), taux de reprise sur checkpoint, bascules `FallbackSearchProvider` et `ModelFallbackMiddleware`.
4. **Qualité en ligne** : évaluateurs automatiques sur échantillon (≥ 90 % groundedness, citations `[n]` valides).

## Règles d'alerte (`src/dra/observability/monitoring.py`)
| Code | Sévérité | Condition | Action |
| --- | --- | --- | --- |
| `BUDGET_80_PCT` | Warning | Coût run ≥ 80 % de `DRA_MAX_COST_USD` | Vérifier `max_gap_loops` / boucles chercheurs |
| `HIGH_ERROR_RATE` | Critical | Taux d'échec > 2 % | Consulter Runbooks LLM / Tavily |
| `LATENCY_P95_BREACH` | Warning | p95 > 1200 s (20 min) | Ajuster `N_JOBS_PER_WORKER` / réplicas |
| `QUALITY_DRIFT` | Critical | Groundedness moyenne < 0,90 | Rejouer `evals/ci_gate.py` et auditer les prompts |
