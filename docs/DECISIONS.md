# Journal des décisions d'architecture (ADR) — Deep Research Agent

## ADR-000 : Verrouillage des versions initiales (T0.1)

- **Date :** 2026-12-01
- **Statut :** Accepté
- **Contexte :** Conformément à la section 3 (« Règle de versions »), les bibliothèques centrales évoluent rapidement (`create_agent`, `middleware`, `deepagents`). Il est nécessaire de figer les versions compatibles dès le démarrage via `uv.lock`.
- **Décision :** Versions résolues et verrouillées avec `uv 0.13.0` sur Python 3.12.9 :
  - `langchain == 1.5.2`
  - `langchain-core == 1.8.5`
  - `langgraph == 1.2.24`
  - `langgraph-checkpoint == 4.3.2`
  - `langgraph-checkpoint-postgres == 3.2.1`
  - `langgraph-prebuilt == 1.1.3`
  - `langgraph-sdk == 0.4.14`
  - `deepagents == 0.7.43`
  - `langsmith == 0.16.3`
  - `langchain-openai == 1.8.5`
  - `langchain-deepseek == 1.2.1`
  - `langchain-google-genai == 4.5.3`
  - `langchain-anthropic == 1.7.13` (transitif via `deepagents`)
  - `langchain-tavily == 0.2.18`
  - `pydantic == 2.14.4`
  - `pydantic-settings == 2.16.3`
  - `structlog == 25.5.0` (borné `<26` pour compatibilité avec `langgraph-api`)
  - `langgraph-cli[inmem] == 0.4.44` (`langgraph-api == 0.17.9`)
- **Conséquences :** Toutes les implémentations doivent vérifier les signatures exactes installées dans `.venv` plutôt que de se fier à la mémoire d'API antérieures.

---

## ADR-001 : Choix de l'architecture hybride (T0.4)

- **Date :** 2026-12-01
- **Statut :** Accepté (validé par l'utilisateur à la porte de la Phase 0)
- **Contexte :** La Phase 0 (T0.3) a comparé sur `deepseek:deepseek-chat` + Tavily :
  - **Baseline A** (`create_deep_agent` + `web_search`) sur les **20 questions** du jeu v0 (`evals/results/t03_baseline_a.json`) :
    - Succès technique : **20/20 (100 %)**, citations présentes : **20/20 (100 %)**
    - Groundedness moyenne (LLM-juge) : **0,855** (< cible **0,90**), complétude moyenne : **0,866**, taux de réussite juge : **75 % (15/20)**
    - Coût total : **0,586 USD** (**0,0293 USD/run**), latence moyenne : **38,45 s**
    - Échecs observés : usage d'agrégateurs SEO/secondaires non vérifiés (`v0-09`, `v0-11`, `v0-13`, `v0-14`), absence de clarification sur question ambiguë (`v0-20` : 45,6 s et 74 K tokens dépensés sans clarifier).
  - **Baseline B** (`Open Deep Research`, borné à 2 chercheurs × 2 itérations) sur **6 cas représentatifs** (`evals/results/t03_baseline_b.json`) :
    - Succès technique : **6/6 (100 %)**, citations présentes : **5/6**
    - Groundedness moyenne : **0,578**, complétude moyenne : **0,400**, taux de réussite juge : **0 % (0/6)**
    - Coût total (6 cas) : **1,450 USD** (**0,242 USD/run**, soit ~8× Baseline A ; jusqu'à **0,51 USD** et **247,8 s** sur un run complet `v0-05`), latence moyenne : **111,07 s**
    - Échecs observés : nœud `clarify_with_user` sur-déclenché avec 3–5 questions même sur une question académique précise (`v0-13`) ou sans réponse (`v0-17`) ; explosion d'appels LLM (189–254 appels sur smoke test) liée au résumé systématique des pages brutes ; absence d'étape de vérification des citations.
- **Décision :** Retenir **l'architecture hybride** décrite en section 4 du plan :
  1. **Graphe externe déterministe (`StateGraph`)** : `clarify` (≤ 1 question, sortie structurée avec retry) → `brief` → `plan` (validation humaine optionnelle via `interrupt`) → `research` (superviseur + chercheurs `create_agent` en contextes isolés) → `verify` (extraction des affirmations, score de fiabilité des sources, rejet des agrégateurs SEO douteux) → `write` (rédacteur unique citant uniquement des `source_id` vérifiés) → `finalize`.
  2. **Maîtrise des coûts et de la latence :** ne pas résumer par LLM chaque page brute par défaut (extraits Tavily + `fetch_page` ciblé sur sources primaires/fiables), appliquer des budgets durs par run et des middlewares de retry/limite/résumé en Phase 3.
- **Conséquences :** La Phase 1 et la Phase 2 implémenteront ce graphe hybride dans `src/dra/`. Le surcoût d'orchestration reste modéré grâce à l'utilisation ciblée de `fetch_page` et au modèle économique pour la compression.

---

## ADR-002 : Cible de déploiement LangSmith Deployment

- **Date :** 2026-12-01
- **Statut :** Accepté (validé par l'utilisateur)
- **Décision :** Cibler **LangSmith Deployment (Agent Server managé)** comme plateforme de déploiement principale.
- **Conséquences :**
  - Le graphe exporté par `langgraph.json` (`src/dra/graph.py:graph`) ne doit **pas** instancier de checkpointer ni de store en dur : le serveur LangSmith les injecte automatiquement.
  - Des hooks/factories optionnels permettent néanmoins d'injecter `AsyncPostgresSaver` ou `MemorySaver` pour le self-host, les tests de reprise (T3.4) et la CI.


