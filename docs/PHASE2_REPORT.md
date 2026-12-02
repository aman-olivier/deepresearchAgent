# Rapport de fin de Phase 2 — MVP du graphe hybride

- **Date :** 2026-12-02
- **Statut :** Terminé (`T2.1` à `T2.6`)

## 1. Fait
- **T2.1** : Schémas d'état (`ResearchState`, `BudgetState`, `Source`, `Finding`, `VerificationReport`, `Report`) et réducteurs (`merge_sources`, `merge_budget`) dans `src/dra/state.py`.
- **T2.2** : Prompts versionnés (hash SHA-256) dans `src/dra/prompts/`, fabrique de modèles `init_chat_model` avec `invoke_structured` et retry, et nœuds `clarify` (≤ 1 question), `brief`, `plan`.
- **T2.3** : Interface `SearchProvider` (+ `PrivateRetriever` réservé v2+), implémentations `TavilySearchProvider`, `ArxivSearchProvider`, `FallbackSearchProvider`, `MockSearchProvider` ; protection SSRF (`ssrf.py`), isolation `<untrusted_web_content>` (`sanitize.py`), outils `web_search`, `academic_search`, `fetch_page`, `think`, `mcp`.
- **T2.4** : Chercheur isolé (`create_agent`) avec filtrage des `source_id` hallucines et limite d'appels outils.
- **T2.5** : Superviseur parallèle (`research_wave`, `assess_gaps`) avec boucle de lacunes bornée et suivi de budget.
- **T2.6** : Rédacteur unique (`write`), `finalize`, nœud `verify` (socle prêt pour T4.1), graphe complet câblé dans `src/dra/graph.py` et tests unitaires + intégration E2E.

## 2. Mesures
- `ruff format --check`, `ruff check`, `pyright` : **0 erreur**.
- `pytest tests/unit tests/integration -v` : **30/30 tests passés** (incluant le test d'intégration E2E clarification → reprise → rapport sourcé).
- Le correctif `structlog.PrintLoggerFactory()` sans figer `sys.stdout` a éliminé les erreurs de flux fermé sous `pytest` / `capsys`.

## 3. Écarts et risques
- La vérification détaillée affirmation-par-affirmation (`T4.1`) et la qualité/dédoublonnage avancé des sources (`T4.2`) sont volontairement réservés à la Phase 4 (un passage structurel vérifie déjà l'existence des `source_id` en Phase 2).
- L'évaluation live du graphe complet sur le jeu v0/v1 sera effectuée après durcissement en Phase 3/4 pour mesurer le franchissement du seuil ≥ 90 %.
