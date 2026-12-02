# Runbooks opérationnels — Deep Research Agent (T6.5)

## 1. Panne du fournisseur LLM principal (DeepSeek)
- **Symptômes :** Hausse des erreurs HTTP 5xx/429, déclenchements répétés de `ModelRetryMiddleware`.
- **Diagnostic :** Vérifier le statut API DeepSeek et les traces LangSmith filtrées sur `status:error`.
- **Mitigation immédiate :**
  1. Activer la bascule automatique via `DRA_MODEL_FALLBACK=openai:gpt-4.1-mini` (ou `google_genai:...`).
  2. En cas de panne totale, basculer `DRA_MODEL_STRONG` / `DRA_MODEL_MEDIUM` / `DRA_MODEL_ECONOMY` dans la configuration de déploiement sans redéployer le code.
- **Vérification :** Confirmer un run test réussi avec trace LangSmith verte.

## 2. Panne du fournisseur de recherche (Tavily)
- **Symptômes :** Erreurs `TavilySearchProvider` dans `research_wave`, bascules `FallbackSearchProvider`.
- **Mitigation :**
  1. Vérifier le quota `TAVILY_API_KEY`.
  2. `FallbackSearchProvider` bascule automatiquement vers `ArxivSearchProvider` pour les requêtes académiques ; pour forcer arXiv seul temporairement : `DRA_SEARCH_PROVIDER=arxiv`.
  3. Réduire `DRA_MAX_PARALLEL_RESEARCHERS=2` si limitation de débit (429).

## 3. Saturation base PostgreSQL (self-host)
- **Symptômes :** Timeouts sur `AsyncPostgresSaver`, latence d'écriture de checkpoints élevée.
- **Mitigation :**
  1. Vérifier les connexions actives et la taille des tables `checkpoints` / `checkpoint_blobs`.
  2. Purger les threads expirés au-delà de `DRA_RETENTION_DAYS=30` via `delete_thread_data`.
  3. Réduire `N_JOBS_PER_WORKER` ou passer sur **LangSmith Deployment Production** (disque autoscaling managé).

## 4. Pic de coût / boucle anormale
- **Symptômes :** Alerte `BUDGET_80_PCT` ou runs atteignant `DRA_MAX_COST_USD`.
- **Mitigation :**
  1. Vérifier que `DRA_MAX_COST_USD=3.0` et `DRA_MAX_DURATION_SECONDS=600` sont actifs.
  2. Abaisser `DRA_MAX_GAP_LOOPS=0` ou `DRA_MAX_TOOL_CALLS_PER_RESEARCHER=4` en surcharge de run.
  3. Inspecter dans LangSmith quel nœud (`research_wave` vs `verify`) consomme le plus de tokens.

## 5. Incident de sécurité (injection de prompt ou SSRF)
- **Symptômes :** Alertes `[SECURITY NOTICE: Potential prompt-injection...]` ou `UnsafeURLError` répétées sur un domaine.
- **Mitigation :**
  1. Ajouter le domaine malveillant dans `DRA_BLOCKED_DOMAINS`.
  2. Extraire le payload fautif, l'ajouter à `evals/datasets/v1_cases.json` et `tests/adversarial/`.
  3. En cas de fuite suspectée, révoquer et rotation immédiate des clés (`DEEPSEEK_API_KEY`, `TAVILY_API_KEY`, `DRA_API_KEY`, `DRA_JWT_SECRET`).

## 6. Retour arrière (Rollback)
1. **LangSmith Deployment :** sélectionner la révision précédente saine dans Control Plane et promouvoir.
2. **Self-host Docker :** redéployer le tag précédent (`docker compose pull && docker compose up -d`).
3. Vérifier `GET /ok` et lancer `uv run python -m evals.ci_gate --sample-size 12`.
