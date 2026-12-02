"""LangGraph Agent Server authentication and rate-limiting hook (T5.3 / T6.1)."""

from __future__ import annotations

from typing import Any

from langgraph_sdk import Auth

from dra.config import get_settings
from dra.security.auth import AuthError, SlidingWindowRateLimiter, verify_credentials

auth = Auth()
_rate_limiter: SlidingWindowRateLimiter | None = None


def _get_limiter() -> SlidingWindowRateLimiter:
    global _rate_limiter
    settings = get_settings()
    if _rate_limiter is None:
        _rate_limiter = SlidingWindowRateLimiter(
            max_requests=settings.rate_limit_requests,
            window_seconds=settings.rate_limit_window_seconds,
        )
    return _rate_limiter


@auth.authenticate
async def authenticate(
    authorization: str | None = None,
    headers: dict[bytes, bytes] | None = None,
) -> Auth.types.MinimalUserDict:
    """Authenticate Agent Server requests via API key or HS256 JWT when enabled."""
    settings = get_settings()
    x_api_key: str | None = None
    if headers:
        for k, v in headers.items():
            key_str = k.decode("utf-8", errors="ignore").lower()
            if key_str == "x-api-key":
                x_api_key = v.decode("utf-8", errors="ignore")
                break

    try:
        user: dict[str, Any] = verify_credentials(
            authorization,
            settings=settings,
            x_api_key=x_api_key,
        )
    except AuthError as exc:
        raise Auth.exceptions.HTTPException(status_code=401, detail=str(exc)) from exc

    identity = str(user["identity"])
    if not _get_limiter().check(identity):
        raise Auth.exceptions.HTTPException(
            status_code=429,
            detail="Rate limit exceeded; retry later.",
        )

    return {
        "identity": identity,
        "permissions": list(user.get("permissions", [])),
    }
