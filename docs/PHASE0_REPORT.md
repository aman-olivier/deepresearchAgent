# Rapport de fin de Phase 0 — Cadrage et baselines

- **Date :** 2026-12-01
- **Fournisseur LLM validé :** DeepSeek (`deepseek:deepseek-chat`, `langchain-deepseek==1.2.1`)
- **Recherche web :** Tavily (`TAVILY_API_KEY`) · **Observabilité :** LangSmith (`deep-research-agent`)

## 1. Fait
- **T0.1** : Dépôt Git initialisé (`main`), environnement `uv` verrouillé (`uv.lock`), `.env.example` et `.env` local (ignoré par Git), tracing LangSmith vérifié sur run réel (`baseline-a-deep-agent`).
- **T0.2** : Jeu d'évaluation v0 de 20 questions FR/EN dans `evals/datasets/v0_questions.json` + critères dans `evals/CRITERIA_V0.md`.
- **T0.3** : Baselines A (`create_deep_agent`) et B (`open_deep_research`) exécutées avec `deepseek-chat` + Tavily et scorées par LLM-juge (`evals/results/t03_baseline_a.json` et `evals/results/t03_baseline_b.json`).
- **T0.4** : ADR-001 rédigée dans `docs/DECISIONS.md` recommandant l'architecture **hybride**.

## 2. Mesures (T0.3)

| Métrique | Baseline A (`create_deep_agent`, n=20) | Baseline B (`Open Deep Research`, n=6 représentatifs) |
| --- | --- | --- |
| Succès technique | 20 / 20 (100 %) | 6 / 6 (100 %) |
| Citations présentes (déterministe) | 20 / 20 (100 %) | 5 / 6 (83 %) |
| Groundedness moyenne (LLM-juge) | **0,855** *(cible ≥ 0,90)* | **0,578** |
| Complétude moyenne (LLM-juge) | **0,866** | **0,400** |
| Taux de réussite juge | **75 %** (15/20) | **0 %** (0/6) |
| Coût total / moyen par run | **0,586 USD** / **0,0293 USD** | **1,450 USD** / **0,2417 USD** |
| Latence moyenne | **38,45 s** | **111,07 s** (233–248 s sur rapports longs) |

## 3. Écarts et risques identifiés
- **Qualité (Baseline A) :** 85,5 % de groundedness (< 90 % cible) à cause de sources SEO secondaires et de l'absence d'étape de vérification (`verify`) + absence de porte de clarification sur `v0-20`.
- **Coût / Latence / Clarification (Baseline B) :** sur-déclenchement de questions multiples de clarification (`v0-13`, `v0-17`, `v0-19`) et coût ~8× supérieur dû aux résumés LLM systématiques de pages brutes.
- **Structured Output avec DeepSeek :** un appel juge sans `.with_retry()` a levé une `ValidationError` (`rationale` manquant) -> corrigé avec `.with_retry(stop_after_attempt=3)` et valeur par défaut ; à appliquer partout en Phase 2.
- **Infrastructure :** `docker` n'est pas installé sur ce poste (à prendre en compte pour Phase 1 `docker-compose` / self-host).

## 4. Porte de décision (Phase 0 -> Phase 1)
Validation utilisateur requise pour :
1. Acter **ADR-001 (architecture hybride)** et démarrer la **Phase 1**.
2. Confirmer la cible de déploiement (ex. **self-host Postgres + Redis** vs **LangSmith Deployment**).
