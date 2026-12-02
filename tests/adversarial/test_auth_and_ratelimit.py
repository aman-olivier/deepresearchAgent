"""Adversarial tests for authentication, JWT/API key validation, and rate limiting (T5.3)."""

from __future__ import annotations

import jwt
from pydantic import SecretStr

from dra.config import Settings
from dra.security.auth import AuthError, SlidingWindowRateLimiter, verify_credentials


def test_api_key_and_jwt_authentication() -> None:
    """Verify API key, HS256 JWT, and rejection of invalid credentials."""
    settings = Settings(
        api_auth_enabled=True,
        api_key=SecretStr("dra-secret-key-123"),
        jwt_secret=SecretStr("super-secret-jwt-signing-key-32bytes"),
    )

    ident = verify_credentials(None, settings=settings, x_api_key="dra-secret-key-123")
    assert ident["identity"] == "api-key-client"

    token = jwt.encode(
        {"sub": "user-42", "permissions": ["runs:read"]},
        "super-secret-jwt-signing-key-32bytes",
        algorithm="HS256",
    )
    jwt_ident = verify_credentials(f"Bearer {token}", settings=settings)
    assert jwt_ident["identity"] == "user-42"

    for bad_auth, bad_key in [(None, None), ("Bearer invalid.tok", None), (None, "wrong")]:
        try:
            verify_credentials(bad_auth, settings=settings, x_api_key=bad_key)
        except AuthError:
            continue
        raise AssertionError("Expected AuthError")


def test_sliding_window_rate_limiter() -> None:
    """Verify per-client rate limiter blocks burst beyond limit and recovers after window."""
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10)
    assert limiter.check("client-a", now=100.0) is True
    assert limiter.check("client-a", now=101.0) is True
    assert limiter.check("client-a", now=102.0) is False
    assert limiter.check("client-b", now=102.0) is True
    assert limiter.check("client-a", now=111.0) is True
