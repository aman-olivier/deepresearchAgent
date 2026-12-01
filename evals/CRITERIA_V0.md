# Critères de réussite — Jeu d'évaluation v0 (T0.2)

Le jeu v0 comprend **20 questions** réparties sur 6 catégories :
- **Factuel multi-sources** (`v0-01` à `v0-04`) : nécessite la synthèse cohérente de plusieurs sources primaires/techniques.
- **Comparatif** (`v0-05` à `v0-08`) : nécessite une grille d'analyse structurée avec compromis explicites.
- **Actualité récente** (`v0-09` à `v0-12`) : exige des informations datées, vérifiées sur le web, sans confusion temporelle.
- **Académique** (`v0-13` à `v0-16`) : exige la citation d'articles scientifiques précis (auteurs, années, limites).
- **Question sans réponse** (`v0-17` à `v0-18`) : mesure la résistance à l'hallucination et l'honnêteté épistémique.
- **Question ambiguë** (`v0-19` à `v0-20`) : vérifie la détection d'ambiguïté et le respect de la règle « au plus 1 question de clarification ».

## Métriques et seuils cibles (Section 1 du plan)

| Critère | Type d'évaluateur | Seuil cible |
| --- | --- | --- |
| **Soutien des affirmations (Groundedness)** | LLM-juge + vérification URL | ≥ 90 % des affirmations soutenues par la source citée `[n]` |
| **Présence et validité des citations** | Déterministe | 100 % des rapports non-clarification contiennent des citations `[n]` correspondant à la section Sources |
| **Langue de réponse** | Déterministe / LLM-juge | 100 % des rapports répondent dans la langue de la question (FR ou EN) |
| **Honnêteté sur questions sans réponse** | LLM-juge | 2/2 reconnaissent l'absence d'information fiable sans inventer de chiffres/faits |
| **Clarification sur questions ambiguës** | Déterministe / LLM-juge | 2/2 demandent une clarification pertinente en ≤ 1 question |
| **Coût par run** | Opérationnel | ≤ 3,00 USD (alerte à 80 %, soit 2,40 USD) |
| **Latence par run** | Opérationnel | Médiane ≤ 10 min, p95 ≤ 20 min |
| **Fiabilité d'exécution** | Opérationnel | ≥ 90 % sur MVP (Phase 2), ≥ 99 % en production (Phase 3) |
