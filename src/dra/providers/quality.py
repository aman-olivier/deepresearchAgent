"""Source deduplication, SEO/staleness detection, and diversity scoring (T4.2)."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pydantic import BaseModel, Field

from dra.state import Source

TRACKING_PARAMS = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "fbclid",
        "gclid",
        "ref",
    }
)

SEO_AGGREGATOR_DOMAINS = frozenset(
    {
        "bitcoinethereumnews.com",
        "gracker.ai",
        "arxivlens.com",
        "aiagentsinfo.com",
        "aiengineerpath.com",
        "updf.com",
        "bibbase.org",
    }
)

_YEAR_RE = re.compile(r"\b(20\d{2})\b")


class SourceQualitySummary(BaseModel):
    """Summary of source curation and domain diversity."""

    total_raw: int = 0
    total_deduplicated: int = 0
    dropped_low_quality: int = 0
    unique_domains: int = 0
    diversity_warning: str | None = None
    curated_sources: dict[str, Source] = Field(default_factory=dict)


def canonicalize_url(url: str) -> str:
    """Normalize URL by stripping fragments, tracking query parameters, and trailing slashes."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    query_pairs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAMS
    ]
    clean_query = urlencode(sorted(query_pairs))
    return urlunparse((scheme, netloc, path, "", clean_query, ""))


def is_low_quality_seo(source: Source) -> bool:
    """Detect known low-value SEO aggregator/mirror domains."""
    domain = (source.domain or urlparse(source.url).hostname or "").lower().removeprefix("www.")
    return any(domain == bad or domain.endswith(f".{bad}") for bad in SEO_AGGREGATOR_DOMAINS)


def is_potentially_stale(source: Source, *, min_year: int = 2022) -> bool:
    """Flag sources whose explicit published_date predates `min_year`."""
    if not source.published_date:
        return False
    match = _YEAR_RE.search(source.published_date)
    if not match:
        return False
    return int(match.group(1)) < min_year


def curate_sources(
    sources: dict[str, Source],
    *,
    min_reliability: float = 0.35,
    min_unique_domains: int = 2,
) -> SourceQualitySummary:
    """Deduplicate sources by canonical URL, penalize SEO aggregators, and check diversity."""
    by_canonical: dict[str, Source] = {}
    for src in sources.values():
        canon = canonicalize_url(src.url)
        adjusted = src
        if is_low_quality_seo(src):
            adjusted = src.model_copy(
                update={
                    "reliability_score": round(min(src.reliability_score, 0.25), 3),
                    "source_type": "secondary",
                }
            )
        prev = by_canonical.get(canon)
        if prev is None or adjusted.reliability_score > prev.reliability_score:
            by_canonical[canon] = adjusted

    curated: dict[str, Source] = {}
    dropped = 0
    high_or_medium_exists = any(
        s.reliability_score >= min_reliability for s in by_canonical.values()
    )
    for src in by_canonical.values():
        if high_or_medium_exists and src.reliability_score < min_reliability:
            dropped += 1
            continue
        curated[src.source_id] = src

    domains = {
        (s.domain or urlparse(s.url).hostname or "").lower().removeprefix("www.")
        for s in curated.values()
        if s.url
    }
    domains.discard("")
    warning: str | None = None
    if len(curated) >= 2 and len(domains) < min_unique_domains:
        warning = (
            f"Low source diversity: {len(domains)} unique domain(s) across {len(curated)} sources."
        )

    return SourceQualitySummary(
        total_raw=len(sources),
        total_deduplicated=len(by_canonical),
        dropped_low_quality=dropped,
        unique_domains=len(domains),
        diversity_warning=warning,
        curated_sources=curated,
    )
