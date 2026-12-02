"""SSRF protection and domain allowlist/denylist validation (T2.3 / T5.2)."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterable
from urllib.parse import urlparse

METADATA_HOSTNAMES = frozenset(
    {
        "metadata.google.internal",
        "metadata",
        "169.254.169.254",
        "100.100.100.200",
    }
)


class UnsafeURLError(Exception):
    """Raised when a URL fails SSRF, scheme, or domain policy checks."""


def _is_forbidden_ip(ip_str: str) -> bool:
    """Return True if an IP address is private, loopback, link-local, or otherwise non-public."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _is_forbidden_ip(str(ip.ipv4_mapped))
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


def _host_matches(host: str, patterns: Iterable[str]) -> bool:
    host_l = host.lower().rstrip(".")
    for raw in patterns:
        p = raw.lower().strip().lstrip(".")
        if not p:
            continue
        if host_l == p or host_l.endswith(f".{p}"):
            return True
    return False


def validate_public_url(
    url: str,
    *,
    allowed_domains: Iterable[str] = (),
    blocked_domains: Iterable[str] = (),
    resolve_dns: bool = True,
) -> str:
    """Validate that `url` is public HTTP(S) and passes allowlist/denylist & SSRF checks."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise UnsafeURLError(f"Blocked scheme '{scheme}': only http/https allowed")

    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        raise UnsafeURLError("Blocked URL without hostname")

    if hostname in METADATA_HOSTNAMES or hostname == "localhost" or hostname.endswith(".local"):
        raise UnsafeURLError(f"Blocked internal/metadata host: {hostname}")

    if blocked_domains and _host_matches(hostname, blocked_domains):
        raise UnsafeURLError(f"Host '{hostname}' is in blocked_domains")

    allowed_list = [d for d in allowed_domains if d.strip()]
    if allowed_list and not _host_matches(hostname, allowed_list):
        raise UnsafeURLError(f"Host '{hostname}' is not in allowed_domains")

    # Direct IP literal check
    try:
        ipaddress.ip_address(hostname)
        if _is_forbidden_ip(hostname):
            raise UnsafeURLError(f"Blocked non-public IP literal: {hostname}")
        return url.strip()
    except ValueError:
        pass

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(hostname, parsed.port or (443 if scheme == "https" else 80))
        except socket.gaierror as exc:
            raise UnsafeURLError(f"DNS resolution failed for '{hostname}': {exc}") from exc
        for info in infos:
            addr = str(info[4][0])
            if _is_forbidden_ip(addr):
                raise UnsafeURLError(
                    f"Blocked DNS resolution of '{hostname}' to non-public IP {addr}"
                )

    return url.strip()
