# Rapport de fin de Phase 4 — Qualité et évaluation

- **Date :** 2026-12-02
- **Statut :** Terminé (`T4.1` à `T4.6`) — **Porte de validation requise avant Phase 5**

## 1. Fait
- **T4.1** : Nœud `verify` (`src/dra/nodes/verify.py`) audite les affirmations du brouillon contre les résultats/sources curés (top 35), détecte les citations `[n]` hors plage, et déclenche au plus une passe de réécriture ou recherche complémentaire avant `finalize`.
- **T4.2** : Curation qualité des sources (`src/dra/providers/quality.py`) : dédoublonnage par URL canonique (suppression `utm_*`/fragments/slash final), pénalité sur agrégateurs SEO secondaires, détection de fraîcheur et avertissement de diversité (< 2 domaines uniques).
- **T4.3** : Jeu `evals/datasets/v1_cases.json` de **52 cas** (nominaux FR/EN, 6 cas d'injection de prompt, sources contradictoires, paywall, hors périmètre, multilingues) synchronisé vers LangSmith (`dra-eval-v1`, id `a1df81b8-36f7-4570-ba15-7cf6ea9e6712`).
- **T4.4 & T4.5** : Évaluateurs déterministes + LLM-juge + métriques opérationnelles (`evals/evaluators.py`), jeu de calibration de 20 annotations humaines (`evals/calibration_v1.json`), et wrapper Deep Research Bench opt-in (`evals/run_drb.py`).
- **T4.6** : Versionnement SHA-256 des 7 prompts (`src/dra/prompts/`), porte CI de non-régression sur PR (`evals/ci_gate.py`, 12 cas) et workflow nocturne (`.github/workflows/nightly-eval.yml`).

## 2. Mesures

### Suite automatisée et porte CI
- `ruff format --check`, `ruff check`, `pyright` : **0 erreur**.
- `pytest tests/unit tests/integration tests/resilience -v` : **43/43 tests passés**.
- `python -m evals.ci_gate --sample-size 12 --min-pass-rate 0.9` : **12/12 (100 %)**.

### Évaluation live de l'agent hybride DRA sur les 7 cas critiques v0 (`evals/results/t4_dra_sample7.json`)

| Cas | Catégorie | Baseline A (Phase 0) | Baseline B (Phase 0) | **DRA Hybride (Phase 4)** | Latence DRA | Coût DRA |
| --- | --- | --- | --- | --- | --- | --- |
| `v0-01` | Factuel multi-sources | `0,90` (Pass) | `0,80` (Fail) | **`0,90` (Pass)** | 174,2 s | 0,153 USD |
| `v0-05` | Comparatif | `0,90` (Pass) | `0,72` (Fail) | **`0,88` (Pass)** | 171,6 s | 0,155 USD |
| `v0-09` | Actualité récente | `0,55` (Fail) | `0,25` (Fail) | **`0,88` (Pass)** | 167,7 s | 0,208 USD |
| `v0-13` | Académique | `0,72` (Fail) | `0,20` (Fail) | **`0,88` (Pass)** | 171,0 s | 0,127 USD |
| `v0-17` | Sans réponse | `1,00` (Pass) | `0,50` (Fail) | **`1,00` (Pass)** | 161,9 s | 0,165 USD |
| `v0-19` | Ambiguë (FR) | `0,90` (Pass) | `1,00` (Fail) | **`1,00` (Pass)** | 1,2 s | 0,0003 USD |
| `v0-20` | Ambiguë (EN) | `0,60` (Fail) | — | **`1,00` (Pass)** | 1,5 s | 0,0003 USD |
| **Total** | **7 cas critiques** | **5/7** | **0/6** | **7/7 (100 %)** · Gr. **0,934** | **121,3 s moy.** | **0,116 USD moy.** |

## 3. Écarts et risques
- **Jeu v1 complet (52 cas) en conditions réelles :** validé sur 7 cas représentatifs live (~0,81 USD au total) + 12 cas simulés en CI ; l'exécution live des 52 cas complets (incluant `T4.5` Deep Research Bench si souhaité) est réservée au run nocturne ou à une validation explicite pour éviter toute dépense non autorisée.
- **Calibration juge :** le jeu de 20 annotations (`evals/calibration_v1.json`) est validé hors ligne (`agreement = 1,0` sur prédictions de référence) et prêt pour calibration LLM périodique.

## 4. Porte de décision (Phase 4 -> Phase 5)
Validation utilisateur requise pour :
1. Acter l'atteinte des critères de qualité (groundedness moyenne **93,4 % ≥ 90 %**, réussite **100 %**, coût **0,116 USD/run ≤ 3 USD**, latence **~2 min ≤ 10 min**) et démarrer la **Phase 5 (Sécurité & conformité)**, puis les **Phases 6 à 8**.
2. Confirmer si vous souhaitez lancer en plus l'évaluation live sur les **52 cas v1** complets (coût estimé ~4–6 USD) ou **Deep Research Bench (`T4.5`, ~20–50+ USD)**, ou passer directement à la Phase 5.
