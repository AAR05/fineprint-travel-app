"""HTML -> heading-aware sections -> chunks.

Design choices (see README "Pipeline design"):
* Only the page's <main> element is read, so site navigation/footer text is not indexed.
* Text keeps its heading path (h1 > h2 > h3 > h4, plus itinerary "Day N" lines), so an
  inclusion list never loses the heading that tells you what it is.
* One chunk per section; long sections are split into ~CHUNK_MAX_WORDS windows with
  CHUNK_OVERLAP_WORDS overlap at line boundaries; tiny sections merge forward.
* Every chunk's text starts with "<package or document> > <heading path>" (contextual header),
  so "Day 15" of one trip is never confused with another trip in embeddings or BM25.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from . import config

HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
BLOCKS = {"p", "li", "div", "section", "article", "tr", "dt", "dd", "br", "ul", "ol", "table", "summary", "details", "button"}
# Volatile or out-of-scope sections (live prices, departure dates, customer reviews, page boilerplate)
DROP_SECTIONS = re.compile(r"^(dates and prices|reviews|what's on this page|feedback)$", re.I)
DAY_LINE = re.compile(r"^Day \d+(\s*[-–•].*)?$")
CLAUSE_LINE = re.compile(r"^\d{1,2}\.\s+[A-Z][A-Za-z ,&/()'-]{2,60}$")  # e.g. "12. Your details" in booking conditions


@dataclass
class Chunk:
    chunk_id: str
    source_id: str
    package_id: str
    package_name: str
    source_type: str
    source_title: str
    section: str
    canonical_url: str
    retrieved_at: str
    text: str          # what is embedded / searched (includes contextual header)
    body: str          # the source text only (used for quotes and display)
    word_count: int


def _clean(s: str) -> str:
    return re.sub(r"[ \t\xa0​‪‬]+", " ", s).strip()


def _lines_with_headings(main: Tag) -> list[tuple[int, str]]:
    """Walk <main> in document order. Returns (level, text): level 1-5 for headings, 0 for text."""
    out: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        text = _clean("".join(buf))
        buf.clear()
        if text:
            out.append((0, text))

    def walk(node) -> None:
        for child in node.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                buf.append(str(child))
            elif isinstance(child, Tag):
                if child.name in ("script", "style", "noscript", "svg", "img", "picture", "form", "nav"):
                    continue
                if child.name in HEADINGS:
                    flush()
                    t = _clean(child.get_text(" "))
                    if t:
                        out.append((HEADINGS[child.name], t))
                    continue
                block = child.name in BLOCKS
                if block:
                    flush()
                walk(child)
                if block:
                    flush()

    walk(main)
    flush()
    # Promote itinerary day lines and numbered policy clauses to level-5 sub-headings.
    return [(5, t) if lvl == 0 and (DAY_LINE.match(t) or CLAUSE_LINE.match(t)) else (lvl, t) for lvl, t in out]


def parse_sections(html: str) -> list[tuple[list[str], list[str]]]:
    """Return [(heading_path, lines)] for the page's main content."""
    soup = BeautifulSoup(html, "html.parser")
    mains = soup.find_all("main")
    main = max(mains, key=lambda m: len(m.get_text())) if mains else soup.body
    sections: list[tuple[list[str], list[str]]] = []
    path: list[tuple[int, str]] = []
    lines: list[str] = []

    def close() -> None:
        if lines:
            sections.append(([t for _, t in path], lines.copy()))
        lines.clear()

    for level, text in _lines_with_headings(main):
        # In the "What's included" summary, "Activities" / "Meals" are styled labels, not <h3>s.
        if level == 0 and text in ("Activities", "Meals") and any(t == "What's included" for _, t in path):
            # Sibling of "Accommodation"/"Transport" (h3), except inside "Optional" where it is a child.
            level = 4 if any(t == "Optional" for _, t in path) else 3
        if level:
            close()
            path = [p for p in path if p[0] < level] + [(level, text)]
        elif not lines or lines[-1] != text:  # drop consecutive duplicates (desktop/mobile copies)
            lines.append(text)
    close()
    return [(p, ls) for p, ls in sections if not any(DROP_SECTIONS.match(h) for h in p)]


def _windows(lines: list[str], max_words: int, overlap: int) -> list[list[str]]:
    """Split lines into windows of <= max_words, overlapping by ~overlap words, at line boundaries."""
    windows, cur, count = [], [], 0
    for line in lines:
        n = len(line.split())
        if cur and count + n > max_words:
            windows.append(cur)
            back, kept = 0, []
            for prev in reversed(cur):  # carry trailing lines forward as overlap
                back += len(prev.split())
                if back > overlap:
                    break
                kept.insert(0, prev)
            cur, count = kept, sum(len(x.split()) for x in kept)
        cur.append(line)
        count += n
    if cur:
        windows.append(cur)
    return windows


def chunk_document(src: dict, package_name: str, html: str | None = None) -> list[Chunk]:
    if html is None:  # indexed corpus: read the saved page; live pages pass their HTML directly
        html = (config.ROOT / src["local_path"]).read_text(encoding="utf-8", errors="replace")
    sections = parse_sections(html)
    doc_label = package_name or src["source_title"]

    # Merge tiny sections (e.g. "Meals: 7 breakfasts / 4 lunches") forward until the group reaches
    # CHUNK_MIN_WORDS. Each merged section keeps its own heading as an inline label above its own
    # lines, and the chunk header names every merged section.
    merged: list[tuple[str, list[str]]] = []
    pending: list[tuple[list[str], list[str]]] = []

    def emit() -> None:
        paths = [p for p, _ in pending]
        if len(pending) == 1:
            path, lines = pending[0]
            title = " > ".join(p for p in path if p != doc_label)
        else:
            parent = paths[0][:-1] if paths[0] else []
            for p in paths[1:]:
                while parent and p[:len(parent)] != parent:
                    parent = parent[:-1]
            def rel(p: list[str]) -> str:  # label relative to the shared parent, e.g. "Optional > Activities"
                return " > ".join(p[len(parent):]) or (p[-1] if p else "")
            names = [rel(p) for p in paths if p]
            title = " > ".join([x for x in parent if x != doc_label] + [" + ".join(dict.fromkeys(names))])
            lines = []
            for path, ls in pending:
                lines += ([f"{rel(path)}:"] if path else []) + ls
        merged.append((title or "(top of page)", lines))
        pending.clear()

    for path, lines in sections:
        pending.append((path, lines))
        if sum(len(x.split()) for _, ls in pending for x in ls) >= config.CHUNK_MIN_WORDS:
            emit()
    if pending:
        emit()

    chunks: list[Chunk] = []
    for section, lines in merged:
        for win in _windows(lines, config.CHUNK_MAX_WORDS, config.CHUNK_OVERLAP_WORDS):
            body = "\n".join(win)
            idx = len(chunks)
            chunks.append(Chunk(
                chunk_id=f"{src['source_id']}_CH{idx:03d}",
                source_id=src["source_id"],
                package_id=src["package_id"],
                package_name=package_name,
                source_type=src["source_type"],
                source_title=src["source_title"],
                section=section,
                canonical_url=src["canonical_url"],
                retrieved_at=src["retrieved_at"],
                text=f"{doc_label} > {section}\n{body}",
                body=body,
                word_count=len(body.split()),
            ))
    return chunks


def load_registry() -> dict[str, dict[str, str]]:
    with config.REGISTRY.open(newline="", encoding="utf-8") as f:
        return {r["package_id"]: r for r in csv.DictReader(f)}


def build_chunks() -> list[Chunk]:
    registry = load_registry()
    with config.MANIFEST.open(newline="", encoding="utf-8") as f:
        sources = [r for r in csv.DictReader(f) if r["collection_status"] == "collected"]
    chunks: list[Chunk] = []
    for src in sources:
        if src["source_type"] == "policy_selector":
            continue  # navigation page between markets; no package or policy content
        name = registry.get(src["package_id"], {}).get("package_name", "")
        chunks.extend(chunk_document(src, name))
    return chunks


def save_chunks(chunks: list[Chunk], path: Path = config.CHUNKS) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def load_chunks(path: Path = config.CHUNKS) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]
