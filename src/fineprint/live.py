"""Live scraping: fetch a travel page from a link, chunk it and answer from it within one browser session.

Polite and safe by design:
- honest User-Agent, robots.txt obeyed, one page per request, size and time limits;
- only public http(s) addresses (no localhost / private network), checked again on every redirect;
- refuses pages whose text is loaded later by JavaScript (the HTML has no facts to cite) instead of guessing;
- sites that block automated clients get a clear message; their blocks are never bypassed.

Pages added this way are kept in the user's session only. They are not written to the shared index.
"""

from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone

from bs4 import BeautifulSoup

from . import config
from .ingest import Chunk, chunk_document

USER_AGENT = "Mozilla/5.0 (compatible; FinePrintTravel-coursework/0.1; reads one page a user asked about)"
ROBOTS_AGENT = "FinePrintTravel"
TIMEOUT = 20
MAX_BYTES = 6_000_000
MIN_WORDS = 150          # less visible text than this = nothing useful to answer from
MAX_TEMPLATE_MARKERS = 15  # many "{{ ... }}" placeholders = a JavaScript template, not the content


class ScrapeError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass
class LivePage:
    url: str
    title: str
    package_id: str
    chunks: list[Chunk]
    words: int
    embeddings: list[list[float]] = field(default_factory=list)
    filename: str = ""  # set for uploaded documents (url is then empty)


def _check_public(url: str) -> None:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ScrapeError("bad_url", "Please paste a full web link starting with https://")
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    except socket.gaierror:
        raise ScrapeError("unreachable", f"Couldn't find the website {parts.hostname}. Check the link.")
    for info in infos:
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ScrapeError("bad_url", "That link points to a private or local address, which FinePrint won't open.")


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_public(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SafeRedirect())


def _get(url: str) -> tuple[bytes, str, str]:
    """Returns (body, content_type, final_url). Raises ScrapeError with a user-facing message."""
    _check_public(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain;q=0.9"})
    host = urllib.parse.urlsplit(url).hostname
    try:
        with _OPENER.open(req, timeout=TIMEOUT) as resp:
            body = resp.read(MAX_BYTES + 1)
            return body, resp.headers.get("Content-Type", ""), resp.geturl()
    except ScrapeError:
        raise
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 429, 503):
            raise ScrapeError("blocked", f"{host} refused the request (HTTP {exc.code}). This site blocks automated "
                                         "readers, so FinePrint can't use it.")
        if exc.code == 404:
            raise ScrapeError("not_found", "That page doesn't exist (HTTP 404). Check the link.")
        raise ScrapeError("http_error", f"{host} returned HTTP {exc.code}.")
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        raise ScrapeError("blocked", f"{host} didn't answer or dropped the connection. Some travel sites (for example "
                                     "MakeMyTrip and Yatra) block all automated readers; FinePrint doesn't bypass that.")


def robots_allows(robots_txt: str, agent: str, url: str) -> bool:
    """RFC 9309 matching (what Google and Bing do; Python's urllib.robotparser misreads common files and ignores
    wildcards). Uses the group naming our agent, else the '*' group; '*' and '$' wildcards; the longest matching rule
    wins and Allow wins a tie. No matching rule = allowed."""
    groups: list[tuple[list[str], list[tuple[bool, str]]]] = []
    agents: list[str] = []
    rules: list[tuple[bool, str]] = []
    for raw in robots_txt.splitlines():
        line = raw.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, value = (x.strip() for x in line.split(":", 1))
        key = key.lower()
        if key == "user-agent":
            if rules:  # a new group starts
                groups.append((agents, rules))
                agents, rules = [], []
            agents.append(value.lower())
        elif key in ("allow", "disallow") and agents:
            if value:  # "Disallow:" with nothing = allow everything
                rules.append((key == "allow", value))
    if agents:
        groups.append((agents, rules))

    me = agent.lower()
    chosen = [r for a, r in groups if any(x != "*" and x in me for x in a)] or [r for a, r in groups if "*" in a]
    parts = urllib.parse.urlsplit(url)
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    best: tuple[int, bool] | None = None
    for allow, pattern in (rule for group in chosen for rule in group):
        regex = "^" + re.escape(pattern).replace(r"\*", ".*")
        regex = regex[:-2] + "$" if regex.endswith(r"\$") else regex
        if re.match(regex, path):
            key = (len(pattern), allow)
            if best is None or key > best:
                best = key
    return True if best is None else best[1]


def _robots_allows(url: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    try:
        body, _, _ = _get(f"{parts.scheme}://{parts.netloc}/robots.txt")
    except ScrapeError as exc:
        if exc.kind in ("not_found", "http_error"):
            return True          # no robots.txt: everything allowed
        raise                    # blocked / unreachable: the site isn't talking to automated clients
    return robots_allows(body.decode("utf-8", errors="replace"), ROBOTS_AGENT, url)


def _visible_words(soup: BeautifulSoup) -> tuple[int, int]:
    for t in soup(["script", "style", "noscript", "template"]):
        t.decompose()
    text = soup.get_text(" ")
    return len(text.split()), text.count("{{")


def _title(soup: BeautifulSoup, url: str) -> str:
    for attrs in ({"property": "og:title"}, {"name": "twitter:title"}):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content", "").strip():
            return tag["content"].strip()[:120]
    for name in ("h1", "title"):
        tag = soup.find(name)
        if tag and tag.get_text(strip=True):
            return re.sub(r"\s+", " ", tag.get_text(" ", strip=True))[:120]
    return urllib.parse.urlsplit(url).hostname or url


def page_from_html(html: str, url: str) -> LivePage:
    """Turn fetched HTML into chunks, or explain why it can't be used."""
    soup = BeautifulSoup(html, "html.parser")
    title = _title(soup, url)
    words, markers = _visible_words(soup)
    if markers > MAX_TEMPLATE_MARKERS or words < MIN_WORDS:
        raise ScrapeError("needs_javascript", "This page loads its trip details later with JavaScript, so the page "
                                              "FinePrint receives has no facts in it (only an empty template). "
                                              "Try the operator's printable itinerary or trip-notes page instead.")
    pid = "LIVE_" + hashlib.sha1(url.encode()).hexdigest()[:8]
    src = {"source_id": pid, "package_id": pid, "source_type": "live_page", "source_title": title,
           "canonical_url": url, "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    chunks = chunk_document(src, title, html=html)
    if not chunks:
        raise ScrapeError("needs_javascript", "FinePrint couldn't find readable text sections on that page.")
    return LivePage(url, title, pid, chunks, words)


def scrape(url: str) -> LivePage:
    """Fetch one page and turn it into chunks. Raises ScrapeError with a message to show the user."""
    url = url.strip()
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    if not _robots_allows(url):
        host = urllib.parse.urlsplit(url).hostname
        raise ScrapeError("disallowed", f"{host}'s robots.txt asks automated readers not to open this page, so "
                                        "FinePrint respects that and won't read it.")
    body, ctype, final_url = _get(url)
    if len(body) > MAX_BYTES:
        raise ScrapeError("too_large", "That page is too large to read (over 6 MB).")
    if "html" not in ctype.lower() and "text/plain" not in ctype.lower():
        raise ScrapeError("not_html", f"That link isn't a web page ({ctype or 'unknown type'}).")
    return page_from_html(body.decode("utf-8", errors="replace"), final_url)


def embed_page(page: LivePage) -> LivePage:
    from .index import embed_passages
    page.embeddings = embed_passages([c.text for c in page.chunks])
    return page


def retrieve_live(question: str, pages: list[LivePage], top_k: int = config.FINAL_TOP_K):
    """Hybrid retrieval (dense + BM25 -> RRF -> optional rerank) over the pages a user added."""
    import numpy as np

    from .index import BM25Index, embed_query
    from .retrieve import Hit, Retrieval, reranker

    chunks = [c for p in pages for c in p.chunks]
    by_id = {c.chunk_id: c for c in chunks}
    emb = np.array([e for p in pages for e in p.embeddings], dtype=np.float32)
    k = config.RERANK_CANDIDATES if config.RERANK_MODEL else config.DENSE_TOP_K
    sims = emb @ np.array(embed_query(question), dtype=np.float32)
    order = np.argsort(-sims)[:k]
    dense = [(chunks[i].chunk_id, float(sims[i])) for i in order]
    lexical = BM25Index(chunks).search(question, None, k)

    scores: dict[str, float] = {}
    for rank, (cid, _) in enumerate(dense, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (config.RRF_K + rank)
    for rank, (cid, _) in enumerate(lexical, start=1):
        scores[cid] = scores.get(cid, 0.0) + config.BM25_WEIGHT / (config.RRF_K + rank)
    ordered = sorted(scores, key=scores.get, reverse=True)
    rer: dict[str, float] = {}
    if config.RERANK_MODEL and ordered:
        pool = ordered[:config.RERANK_POOL]
        rer = {c: float(s) for c, s in zip(pool, reranker(config.RERANK_MODEL).predict(
            [(question, by_id[c].text) for c in pool]))}
        ordered = sorted(pool, key=rer.get, reverse=True)
    d_rank = {cid: r for r, (cid, _) in enumerate(dense, start=1)}
    l_rank = {cid: r for r, (cid, _) in enumerate(lexical, start=1)}
    d_sim = dict(dense)
    hits = [Hit(by_id[c], scores[c], d_rank.get(c), l_rank.get(c), d_sim.get(c), rer.get(c)) for c in ordered[:top_k]]
    best = max((s for _, s in dense), default=0.0)
    return Retrieval(question, [p.package_id for p in pages], hits, best, [])
