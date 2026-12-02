# Deep Research Agent (DRA)

Agent de recherche approfondie production-grade construit avec **LangChain**, **LangGraph**, **DeepSeek** et **LangSmith Deployment**.

## Architecture hybride (ADR-001 / ADR-002)

```
Utilisateur -> [clarify (<=1 question)] -> [brief] -> [plan (+ interrupt HITL optionnel)]
  -> [research_wave (N chercheurs isolés en parallèle)]
  -> [assess_gaps (boucle bornée)]
  -> [write (rédacteur unique, top 35 sources curées)]
  -> [verify (audit claim-par-claim & citations)]
  -> [finalize (rapport Markdown + ## Sources)]
```

Voir [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/DECISIONS.md](docs/DECISIONS.md), [docs/API_CONTRACT.md](docs/API_CONTRACT.md) et [docs/RUNBOOKS.md](docs/RUNBOOKS.md).

## Démarrage rapide

```bash
uv sync
cp .env.example .env   # renseigner DEEPSEEK_API_KEY, TAVILY_API_KEY, LANGSMITH_API_KEY
uv run langgraph dev --no-browser
```

Ou via l'interface web intégrée (Phase 7) :
```bash
uv run uvicorn dra.api.app:create_app --factory --port 8080
```

## Vérifications CI & Évaluations

```bash
uv run ruff check src evals tests
uv run ruff format --check src evals tests
uv run pyright
uv run pytest -v
uv run python -m evals.ci_gate --sample-size 12 --min-pass-rate 0.9
```
