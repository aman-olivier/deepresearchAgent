# Rapport de fin de Phase 5 — Sécurité et conformité

- **Date :** 2026-12-02
- **Statut :** Terminé (`T5.1` à `T5.5`)

## 1. Fait
- **T5.1** : Détection heuristique d'injections (`detect_prompt_injection`), neutralisation de balises usurpées (`[SYSTEM_TEXT_QUOTED]`, `[/untrusted_web_content]`), suppression des commentaires HTML/scripts, et tests adversariaux sur les 6 payloads `v1_cases.json` (`tests/adversarial/test_prompt_injection.py`).
- **T5.2** : Protection SSRF IPv4/IPv6 (`::1`, `::ffff:127.0.0.1`, métadonnées cloud, `file://`), allowlist/denylist de domaines, respect de `robots.txt` (`src/dra/security/robots.py`), et tests adversariaux (`tests/adversarial/test_ssrf_and_robots.py`).
- **T5.3** : Authentification par clé API (`hmac.compare_digest`) / JWT HS256 et rate limiter glissant par client (`src/dra/security/auth.py` + `tests/adversarial/test_auth_and_ratelimit.py`).
- **T5.4** : Rédaction PII/secrets (`redact_sensitive_text`), politique de rétention 30 jours (`retention_days=30`), journal d'audit structuré (`audit_event`), et suppression sur demande (`delete_thread_data`) dans `src/dra/security/privacy.py`.
- **T5.5** : SBOM CycloneDX 1.5 (`docs/sbom.cdx.json`), workflow sécurité GitHub Actions (`.github/workflows/security.yml`), configuration `.github/dependabot.yml` et audit `pip-audit`.

## 2. Mesures
- `ruff format --check`, `ruff check`, `pyright` : **0 erreur**.
- `pytest -v` (`unit`, `integration`, `resilience`, `adversarial`) : **51/51 tests passés**.
- `uvx pip-audit` sur les dépendances verrouillées : **`No known vulnerabilities found`**.

## 3. Écarts et risques
- Le rate limiter intégré est en mémoire par processus (`SlidingWindowRateLimiter`) : sous LangSmith Deployment multi-réplicas ou self-host multi-workers, il devra s'appuyer sur Redis (prévu en `docker-compose.yml` et documenté en Phase 6).
