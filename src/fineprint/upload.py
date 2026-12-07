"""Uploaded documents: answer from a user's own trip files (PDF, Word, text, Markdown, saved web pages).

Each file is turned into simple HTML (headings + paragraphs) and goes through the same chunker as the indexed
corpus, so passages, retrieval and citations work exactly as for pages added by link. PDFs keep one section per page
("Page 3"), so a citation tells the reader where to look.

Like linked pages, uploads stay in the user's session only (in memory) and are never written to disk or to the shared
index. Scanned PDFs (images with no text layer) are refused with the reason: FinePrint does not OCR.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import io
import re
from datetime import datetime, timezone
from pathlib import PurePath

from .ingest import chunk_document
from .live import LivePage, ScrapeError

MAX_BYTES = 10_000_000
MAX_PDF_PAGES = 300
MIN_WORDS = 20            # fewer words than this = nothing to answer from
SUPPORTED = ("pdf", "docx", "txt", "md", "html", "htm")


def _p(text: str) -> str:
    return f"<p>{html_lib.escape(text)}</p>"


def _h(level: int, text: str) -> str:
    return f"<h{level}>{html_lib.escape(text)}</h{level}>"


def _pdf_html(data: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ScrapeError("encrypted", "This PDF is password-protected. Remove the password and upload it again.")
        pages = list(reader.pages)
    except ScrapeError:
        raise
    except Exception:
        raise ScrapeError("bad_file", "This PDF is damaged or not really a PDF, so FinePrint can't read it.")
    if len(pages) > MAX_PDF_PAGES:
        raise ScrapeError("too_large", f"This PDF has {len(pages)} pages; FinePrint reads up to {MAX_PDF_PAGES}.")
    parts = []
    for n, page in enumerate(pages, start=1):
        lines = [ln.strip() for ln in (page.extract_text() or "").splitlines() if ln.strip()]
        if lines:
            parts.append(_h(2, f"Page {n}") + "".join(_p(ln) for ln in lines))
    return "".join(parts)


def _docx_html(data: bytes) -> str:
    import docx

    try:
        doc = docx.Document(io.BytesIO(data))
    except Exception:
        raise ScrapeError("bad_file", "This Word file is damaged or isn't a .docx file (old .doc files aren't "
                                      "supported: save it as .docx first).")
    parts = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name if para.style is not None else "").lower()
        m = re.match(r"heading (\d)", style)
        if m:
            parts.append(_h(min(int(m.group(1)) + 1, 5), text))
        elif style == "title":
            parts.append(_h(1, text))
        else:
            parts.append(_p(text))
    for table in doc.tables:  # inclusions/exclusions often sit in tables
        for row in table.rows:
            cells = list(dict.fromkeys(c.text.strip() for c in row.cells if c.text.strip()))
            if cells:
                parts.append(_p(" | ".join(cells)))
    return "".join(parts)


def _text_html(text: str) -> str:
    """Plain text or Markdown: '#' lines become headings, other non-empty lines become paragraphs."""
    parts = []
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"^(#{1,5})\s+(.+)$", line)
        if m:
            parts.append(_h(len(m.group(1)), m.group(2).strip()))
        elif line:
            parts.append(_p(re.sub(r"^[-*+]\s+", "", line)))
    return "".join(parts)


def _words(html: str) -> int:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "noscript", "template"]):
        t.decompose()
    return len(soup.get_text(" ").split())


def read_upload(filename: str, data: bytes) -> LivePage:
    """Turn one uploaded file into passages. Raises ScrapeError with a message to show the user."""
    name = PurePath(filename).name or "document"
    ext = PurePath(name).suffix.lower().lstrip(".")
    if ext not in SUPPORTED:
        raise ScrapeError("unsupported", f"{name}: FinePrint reads PDF, Word (.docx), text (.txt), Markdown (.md) "
                                         "and saved web pages (.html).")
    if len(data) > MAX_BYTES:
        raise ScrapeError("too_large", f"{name} is over {MAX_BYTES // 1_000_000} MB.")

    title = re.sub(r"[_-]+", " ", PurePath(name).stem).strip() or name
    if ext in ("html", "htm"):  # a saved web page: chunk the page itself
        html = data.decode("utf-8", errors="replace")
    else:
        body = {"pdf": _pdf_html, "docx": _docx_html}.get(ext, lambda d: _text_html(d.decode("utf-8", "replace")))(data)
        html = f"<html><body><main><h1>{html_lib.escape(title)}</h1>{body}</main></body></html>"

    words = _words(html)
    if words < MIN_WORDS:
        hint = (" It looks like a scanned PDF (pictures of pages, no text layer), which FinePrint can't read. Try a "
                "text PDF from the operator, or paste the text into a .txt file.") if ext == "pdf" else ""
        raise ScrapeError("no_text", f"{name} has almost no readable text.{hint}")

    pid = "DOC_" + hashlib.sha1(data).hexdigest()[:8]
    src = {"source_id": pid, "package_id": pid, "source_type": "uploaded_doc", "source_title": name,
           "canonical_url": "", "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    chunks = chunk_document(src, title, html=html)
    if not chunks:
        raise ScrapeError("no_text", f"FinePrint couldn't find readable text sections in {name}.")
    return LivePage(url="", title=title, package_id=pid, chunks=chunks, words=words, filename=name)
