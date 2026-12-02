"""robots.txt policy checker for polite and compliant web fetching (T5.2)."""

from __future__ import annotations

from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx


async def is_url_allowed_by_robots(
    url: str,
    *,
    user_agent: str = "DeepResearchAgent",
    timeout: float = 5.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> bool:
    """Fetch `<scheme>://<netloc>/robots.txt` and check if `user_agent` may fetch `url`.

    Fails open when robots.txt is absent (404/network error) and enforces explicit Disallow rules.
    """
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    kwargs: dict[str, object] = {"timeout": timeout, "follow_redirects": False}
    if transport is not None:
        kwargs["transport"] = transport

    try:
        async with httpx.AsyncClient(**kwargs) as client:  # type: ignore[arg-type]
            resp = await client.get(robots_url)
            if resp.status_code != 200:
                return True
            parser = RobotFileParser()
            parser.parse(resp.text.splitlines())
            return parser.can_fetch(user_agent, url)
    except httpx.HTTPError:
        return True
