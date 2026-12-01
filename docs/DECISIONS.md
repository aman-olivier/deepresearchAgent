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
  - `structlog == 26.1.0`
- **Conséquences :** Toutes les implémentations doivent vérifier les signatures exactes installées dans `.venv` plutôt que de se fier à la mémoire d'API antérieures.
