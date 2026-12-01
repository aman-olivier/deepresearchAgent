# Runbooks opérationnels — Deep Research Agent

*(Document initial créé en Phase 1 T1.1 — complété en Phase 6 T6.5.)*

## 1. Panne du fournisseur LLM principal (DeepSeek)
- Basculer via `DRA_MODEL_STRONG` / `DRA_MODEL_MEDIUM` / `DRA_MODEL_ECONOMY` ou via `ModelFallbackMiddleware` configuré sur un fournisseur secondaire (`DRA_MODEL_FALLBACK`).

## 2. Panne du fournisseur de recherche (Tavily)
- Vérifier le quota `TAVILY_API_KEY` et activer le fournisseur secondaire via `DRA_SEARCH_FALLBACK`.

## 3. Pic de coût ou boucle d'appels
- Vérifier `DRA_MAX_COST_USD` (plafond dur par run) et les alertes LangSmith à 80 %.
