"""Adversarial SSRF and robots.txt compliance tests (T5.2)."""

from __future__ import annotations

import httpx

from dra.config import Settings
from dra.security.ssrf import UnsafeURLError, validate_public_url
from dra.tools.fetch import fetch_page_content


def test_ssrf_blocks_ipv6_loopback_mapped_ipv4_and_allowlist() -> None:
    """Verify SSRF blocks ::1, ::ffff:127.0.0.1, metadata hosts, and enforces allowlist."""
    for url in [
        "http://[::1]:8000/secret",
        "http://[::ffff:127.0.0.1]/admin",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "file:///C:/Windows/System32/drivers/etc/hosts",
        "ftp://example.org/data",
    ]:
        try:
            validate_public_url(url, resolve_dns=False)
        except UnsafeURLError:
            continue
        raise AssertionError(f"Expected UnsafeURLError for {url}")

    # Allowlist enforcement
    try:
        validate_public_url(
            "https://evil.example.com/page",
            allowed_domains=["docs.langchain.com"],
            resolve_dns=False,
        )
        raise AssertionError("Expected allowlist rejection")
    except UnsafeURLError:
        pass

    assert (
        validate_public_url(
            "https://docs.langchain.com/oss",
            allowed_domains=["langchain.com"],
            resolve_dns=False,
        )
        == "https://docs.langchain.com/oss"
    )


async def test_fetch_respects_robots_txt_disallow() -> None:
    """Verify `fetch_page_content` honors `Disallow` directives in robots.txt."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(
                200,
                text="User-agent: *\nDisallow: /private/\n",
                headers={"content-type": "text/plain"},
            )
        return httpx.Response(200, text="<p>Secret</p>", headers={"content-type": "text/html"})

    transport = httpx.MockTransport(handler)
    cfg = Settings(respect_robots_txt=True)

    blocked = await fetch_page_content(
        "https://93.184.216.34/private/report",
        settings=cfg,
        transport=transport,
        resolve_dns=False,
    )
    assert blocked.ok is False
    assert blocked.error_kind == "Blocked"
    assert "robots.txt" in blocked.error_detail

    allowed = await fetch_page_content(
        "https://93.184.216.34/public/report",
        settings=cfg,
        transport=transport,
        resolve_dns=False,
    )
    assert allowed.ok is True
