"""Robust web scraping helpers for live market intelligence."""
from __future__ import annotations

import concurrent.futures
import html
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/129.0.0.0 Safari/537.36"
)
DEFAULT_TIMEOUT = 10.0
_MAX_PAGE_BYTES = 800_000
_MAX_TEXT_CHARS = 10_000


@dataclass
class SearchDocument:
    """Structured search result with scraped page contents."""

    title: str
    url: str
    snippet: str
    text: str
    status: int
    provider: str


def search_web(
    query: str,
    *,
    max_results: int = 6,
    timeout: float = DEFAULT_TIMEOUT,
) -> List[SearchDocument]:
    """Search the public web and return scraped page excerpts."""
    hits: List[_SearchHit] = []
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=timeout, trust_env=True) as client:
        for provider in (_search_bing, _search_duckduckgo):
            try:
                provider_hits = provider(client, query, max_results)
            except Exception:
                continue
            hits.extend(provider_hits)
    deduped = _dedupe_hits(hits)[:max_results]
    documents: List[SearchDocument] = []
    if not deduped:
        return documents

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(deduped))) as executor:
        futures = [
            executor.submit(_scrape_document, hit, timeout)
            for hit in deduped
        ]
        for future in concurrent.futures.as_completed(futures):
            doc = future.result()
            if doc is not None:
                documents.append(doc)
    return documents


@dataclass
class _SearchHit:
    provider: str
    title: str
    url: str
    snippet: str


def _search_bing(client: httpx.Client, query: str, max_results: int) -> List[_SearchHit]:
    params = {"q": query}
    response = client.get("https://www.bing.com/search", params=params)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "lxml")
    hits: List[_SearchHit] = []
    for node in soup.select("li.b_algo"):
        anchor = node.select_one("h2 a")
        if not anchor:
            continue
        title = anchor.get_text(strip=True)
        url = anchor.get("href", "")
        snippet_node = node.select_one(".b_caption p")
        snippet = snippet_node.get_text(" ", strip=True) if snippet_node else ""
        normalized = _normalize_url(url)
        if not normalized:
            continue
        hits.append(
            _SearchHit(
                provider="bing",
                title=title,
                url=normalized,
                snippet=snippet,
            )
        )
        if len(hits) >= max_results:
            break
    return hits


def _search_duckduckgo(client: httpx.Client, query: str, max_results: int) -> List[_SearchHit]:
    response = client.post(
        "https://duckduckgo.com/html/",
        data={"q": query},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "lxml")
    hits: List[_SearchHit] = []
    for node in soup.select("div.result"):
        anchor = node.select_one("a.result__a")
        if not anchor:
            continue
        title = anchor.get_text(strip=True)
        url = anchor.get("href", "")
        snippet_node = node.select_one("div.result__snippet")
        snippet = snippet_node.get_text(" ", strip=True) if snippet_node else ""
        normalized = _normalize_url(url)
        if not normalized:
            continue
        hits.append(
            _SearchHit(
                provider="duckduckgo",
                title=title,
                url=normalized,
                snippet=snippet,
            )
        )
        if len(hits) >= max_results:
            break
    return hits


def _scrape_document(hit: _SearchHit, timeout: float) -> Optional[SearchDocument]:
    try:
        with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True, trust_env=True) as client:
            response = client.get(hit.url)
            status = response.status_code
            if status >= 400:
                return SearchDocument(hit.title, hit.url, hit.snippet, "", status, hit.provider)
            content = response.text
            if len(content) > _MAX_PAGE_BYTES:
                content = content[:_MAX_PAGE_BYTES]
    except Exception:
        return None

    if _looks_like_block_page(content):
        return None

    soup = BeautifulSoup(content, "lxml")
    title = _choose_title(hit.title, soup)
    text = _extract_visible_text(soup)
    if not text:
        return SearchDocument(title, hit.url, hit.snippet, "", status, hit.provider)
    return SearchDocument(
        title=title,
        url=hit.url,
        snippet=hit.snippet,
        text=text,
        status=status,
        provider=hit.provider,
    )


def _choose_title(fallback: str, soup: BeautifulSoup) -> str:
    node = soup.find("title")
    if not node:
        return fallback
    candidate = node.get_text(strip=True)
    return candidate or fallback


def _extract_visible_text(soup: BeautifulSoup) -> str:
    for script in soup(["script", "style", "noscript"]):
        script.decompose()
    text_chunks: List[str] = []
    for node in soup.find_all(text=True):
        stripped = node.strip()
        if not stripped:
            continue
        text_chunks.append(stripped)
        if sum(len(chunk) for chunk in text_chunks) >= _MAX_TEXT_CHARS:
            break
    combined = " ".join(text_chunks)
    combined = html.unescape(combined)
    combined = re.sub(r"\s+", " ", combined)
    return combined[:_MAX_TEXT_CHARS]


def _normalize_url(url: str) -> Optional[str]:
    if not url:
        return None
    parsed = urlparse(url)
    if not parsed.scheme:
        url = urljoin("https://", url)
        parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return None
    return url


def _dedupe_hits(hits: Iterable[_SearchHit]) -> List[_SearchHit]:
    seen: set[str] = set()
    unique: List[_SearchHit] = []
    for hit in hits:
        key = hit.url.split("#", 1)[0]
        if key in seen:
            continue
        seen.add(key)
        unique.append(hit)
    return unique


def _looks_like_block_page(content: str) -> bool:
    lowered = content.lower()
    block_tokens = ("captcha", "enable javascript", "access denied", "are you a robot")
    return any(token in lowered for token in block_tokens)


__all__ = ["SearchDocument", "search_web"]
