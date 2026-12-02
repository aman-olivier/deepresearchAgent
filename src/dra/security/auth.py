"""API authentication (API key / JWT) and sliding-window rate limiter (T5.3)."""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque
from typing import Any

import jwt

from dra.config import Settings


class AuthError(PermissionError):
    """Raised when API authentication fails."""


class RateLimitExceededError(RuntimeError):
    """Raised when a client exceeds the configured request rate limit."""


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_id: str, *, now: float | None = None) -> bool:
        """Record a request for `client_id` and return True if allowed, False if rate-limited."""
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds
        with self._lock:
            q = self._buckets[client_id]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(ts)
            return True


def verify_credentials(
    authorization_header: str | None,
    *,
    settings: Settings,
    x_api_key: str | None = None,
) -> dict[str, Any]:
    """Verify API key (`x-api-key`) or Bearer JWT (`Authorization: Bearer ...`)."""
    if not settings.api_auth_enabled:
        return {"identity": "anonymous-dev", "permissions": ["runs:read", "runs:write"]}

    expected_key = settings.api_key.get_secret_value() if settings.api_key else None
    provided_key = x_api_key
    if not provided_key and authorization_header and authorization_header.startswith("ApiKey "):
        provided_key = authorization_header[len("ApiKey ") :].strip()

    if expected_key and provided_key and hmac.compare_digest(provided_key, expected_key):
        return {"identity": "api-key-client", "permissions": ["runs:read", "runs:write"]}

    if authorization_header and authorization_header.startswith("Bearer "):
        token = authorization_header[len("Bearer ") :].strip()
        jwt_secret = settings.jwt_secret.get_secret_value() if settings.jwt_secret else None
        if not jwt_secret:
            raise AuthError("JWT secret is not configured")
        try:
            claims = jwt.decode(token, jwt_secret, algorithms=["HS256"])
            return {
                "identity": str(claims.get("sub", "jwt-user")),
                "permissions": claims.get("permissions", ["runs:read", "runs:write"]),
            }
        except jwt.PyJWTError as exc:
            raise AuthError(f"Invalid bearer token: {exc}") from exc

    raise AuthError("Missing or invalid API credentials")
