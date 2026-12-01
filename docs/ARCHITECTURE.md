# Architecture — Deep Research Agent (Hybride)

Conformément à **ADR-001** et **ADR-002**, l'agent suit une architecture hybride combinant :

1. **Un graphe externe déterministe (`StateGraph` LangGraph)** :
   ```
   Utilisateur
     -> [1. clarify] (<= 1 question, structurée)
     -> [2. brief] (ResearchBrief)
     -> [3. plan] (ResearchPlan + interrupt humain optionnel)
     -> [4. research] (Superviseur -> N chercheurs en parallèle, contexte isolé, K boucles de lacunes)
     -> [5. verify] (extraction des affirmations + vérification/fiabilité des sources)
     -> [6. write] (rédacteur unique, citations [n] par source_id vérifié)
     -> [7. finalize] (rapport final Markdown + sources + métriques)
   ```
2. **Des agents internes autonomes (`create_agent`)** pour le superviseur et les chercheurs, encadrés par des middlewares de retry, fallback, limites d'appels, résumé de contexte et budgets.
3. **Déploiement cible : LangSmith Deployment** (`langgraph.json` -> `src/dra/graph.py:graph`) sans checkpointer ni store codés en dur dans le graphe par défaut (injectés par le serveur).
