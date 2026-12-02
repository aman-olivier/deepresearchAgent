# Contrat d'API — Deep Research Agent (T7.1)

L'agent expose deux interfaces compatibles :
1. **LangGraph Agent Server** (`langgraph.json` -> `deep_research_agent`), compatible avec `agent-chat-ui`, le SDK LangGraph (`langgraph-sdk`) et LangSmith Deployment.
2. **Passerelle HTTP/SSE légère (`dra.api.app:create_app`)** exposant l'interface chat minimale, l'export Markdown/PDF et le retour utilisateur vers LangSmith.

## Authentification (lorsque `DRA_API_AUTH_ENABLED=true`)
- En-tête `x-api-key: <DRA_API_KEY>` ou `Authorization: Bearer <JWT HS256>`.

## Endpoints principaux (`dra.api.app`)

### `GET /health`
Retourne `{"ok": true, "version": "0.1.0"}`.

### `POST /api/runs`
Lance un run (ou reprend après clarification) sur un `thread_id`.
```json
{
  "question": "Comparez DuckDB et Polars.",
  "thread_id": "optional-uuid",
  "configurable": {
    "require_plan_approval": false,
    "max_parallel_researchers": 3
  }
}
```
Réponse `200` :
- `status`: `"completed"` | `"clarification_needed"` | `"awaiting_plan_approval"`
- `thread_id`: identifiant du thread
- `run_id`: identifiant du run LangSmith
- `question`: question de clarification si `clarification_needed`
- `interrupt`: charge d'approbation du plan si `awaiting_plan_approval`
- `report_markdown`: rapport final Markdown si `completed`
- `sources`: liste des sources curées (`source_id`, `title`, `url`, `reliability_score`)

### `GET /api/runs/{thread_id}/stream?question=...`
Flux `text/event-stream` (SSE) émettant les événements de progression par phase (`clarify`, `brief`, `plan`, `research_wave`, `assess_gaps`, `write`, `verify`, `finalize`) puis `done`.

### `POST /api/runs/{thread_id}/resume`
Reprend un run interrompu à la validation du plan (`Command(resume=...)`).
```json
{
  "approved": true,
  "feedback": "",
  "tasks": []
}
```

### `GET /api/runs/{thread_id}/export?format=md|pdf`
Télécharge le rapport final du thread au format Markdown (`text/markdown`) ou PDF (`application/pdf`).

### `POST /api/feedback`
Envoie un retour utilisateur (pouce haut/bas + commentaire) vers LangSmith (`create_feedback`) et l'enregistre pour enrichir le jeu d'évaluation.
```json
{
  "run_id": "uuid",
  "score": 1,
  "comment": "Sources primaires bien vérifiées."
}
```
