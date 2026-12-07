"""FinePrint Travel: ask what a tour package really includes, with every answer tied to its source.

Run:  .venv/Scripts/streamlit run app.py
"""

from __future__ import annotations

import html
import sys
import warnings
from pathlib import Path

import streamlit as st

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fineprint import config  # noqa: E402

st.set_page_config(page_title="FinePrint Travel", page_icon="🔎", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1180px;}
#MainMenu, footer {visibility: hidden;}
.fp-hero {background: linear-gradient(135deg, #0F766E 0%, #134E4A 100%); color: #fff; border-radius: 1rem;
          padding: 1.6rem 2rem 1.4rem; margin-bottom: 1.4rem; box-shadow: 0 6px 22px rgba(15,118,110,.18);}
.fp-eyebrow {letter-spacing: .18em; font-size: .75rem; font-weight: 700; opacity: .85; text-transform: uppercase;}
.fp-hero h1 {color: #fff !important; font-family: Georgia, "Times New Roman", serif; font-size: 2.3rem;
             margin: .25rem 0 .4rem; padding: 0; line-height: 1.15;}
.fp-hero p {opacity: .92; font-size: 1.02rem; margin: 0 0 .9rem; max-width: 52rem;}
.fp-stats {display: flex; gap: .5rem; flex-wrap: wrap;}
.fp-stat {background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); border-radius: 999px;
          padding: .22rem .8rem; font-size: .85rem;}
.fp-label {font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; color: #5B6B66; font-weight: 700;
           margin: .4rem 0 .35rem;}
.fp-chips {display: flex; gap: .4rem; flex-wrap: wrap; margin: .2rem 0 .3rem;}
.fp-chip {background: #EEF3F1; border: 1px solid #DDE3E0; color: #34433F; border-radius: 999px;
          padding: .15rem .65rem; font-size: .8rem;}
.fp-status {display: inline-block; font-weight: 700; border-radius: 999px; padding: .25rem .85rem;
            font-size: .9rem; margin-bottom: .5rem;}
.fp-answered {background: #DCFCE7; color: #166534;}
.fp-declined {background: #FEF3C7; color: #92400E;}
.fp-error {background: #FEE2E2; color: #991B1B;}
div[data-testid="stButton"] button {text-align: left; min-height: 3.1rem;}
section[data-testid="stSidebar"] h1 {font-family: Georgia, serif;}
</style>
""", unsafe_allow_html=True)

if not config.GEMINI_API_KEY:  # Streamlit Community Cloud: the key lives in the app's Secrets, not in .env
    try:
        config.GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:  # no secrets file locally
        pass

EXAMPLES = [
    "How many breakfasts are included on India South & North?",
    "Are national park entrance fees included on Best of Western USA?",
    "Are dinners included on Costa Rica Experience?",
    "What happens if I cancel 30 days before departure?",
    "Does every hotel on Highlights of Thailand have free Wi-Fi?",
    "Book me on Iceland Discovery for next June.",
]

STATUS_STYLE = {
    "answered": ("✓", "Answered from the documents"),
    "declined": ("⚠", "Not answered — see why below"),
    "error": ("✕", "Could not generate an answer"),
}


def chips(items: list[str]) -> None:
    st.markdown('<div class="fp-chips">' + "".join(f'<span class="fp-chip">{html.escape(t)}</span>' for t in items)
                + "</div>", unsafe_allow_html=True)
DECLINE_REASON = {
    "out_of_scope": "Outside what FinePrint can do (bookings, live prices or availability, visa decisions).",
    "low_relevance": f"No indexed passage was close enough to the question (best match below {config.MIN_RELEVANCE}).",
    "not_in_evidence": "The model read the retrieved passages and found they don't establish an answer.",
    "no_valid_citation": "The model's answer did not cite a retrieved passage, so it is withheld.",
}


@st.cache_resource(show_spinner="Loading the index and embedding model…")
def load_backend():
    """Returns (registry, chunk_count) or raises if the corpus has not been built."""
    from fineprint.index import chroma_collection, load_all
    from fineprint.ingest import load_registry

    if not config.CHUNKS.exists():
        raise FileNotFoundError("data/processed/chunks.jsonl is missing")
    chunks, _ = load_all()
    count = chroma_collection().count()
    if config.RERANK_MODEL:  # load once at startup so the first question isn't slow
        from fineprint.retrieve import reranker
        reranker(config.RERANK_MODEL)
    if not chunks or count == 0:
        raise FileNotFoundError("the vector index is empty")
    return load_registry(), count


def source_card(i: int, hit, cited: bool) -> None:
    c = hit.chunk
    scope = (f"Page you added ({c.package_name})" if c.source_type == "live_page" else
             f"Document you uploaded ({c.source_title})" if c.source_type == "uploaded_doc" else
             c.package_name if c.package_id else "General booking conditions (all trips)")
    label = f"{'✅ ' if cited else ''}[C{i}] {c.source_title} — {c.section}"
    when = "Uploaded" if c.source_type == "uploaded_doc" else "Retrieved"
    with st.expander(label, expanded=cited):
        st.caption(f"Scope: {scope} · {when} {c.retrieved_at[:10]} · "
                   f"similarity {hit.similarity:.2f}" if hit.similarity is not None else
                   f"Scope: {scope} · {when} {c.retrieved_at[:10]} · keyword match")
        if c.canonical_url:
            st.markdown(f"[{c.canonical_url}]({c.canonical_url})")
        excerpt = c.body if len(c.body) <= 1200 else c.body[:1200] + " …"
        st.text(excerpt)


# ---------- sidebar ----------
st.sidebar.title("🔎 FinePrint Travel")
st.sidebar.caption("Evidence-backed answers about what tour packages include and exclude: the indexed Intrepid "
                   "trips, or any trip page you add by link below.")

try:
    registry, n_chunks = load_backend()
except Exception as exc:  # empty or missing corpus
    st.title("FinePrint Travel")
    st.error(f"The document index isn't ready ({exc}). Build it first:\n\n"
             "`.venv/Scripts/python scripts/build_index.py`")
    st.stop()

names = {pid: f"{row['package_name']} ({row['package_code']}, {row['duration_days']} days)" for pid, row in registry.items()}
selected = st.sidebar.multiselect("Limit to packages (optional)", list(names), format_func=names.get,
                                  help="Leave empty to let FinePrint detect the trip named in your question.")
st.sidebar.divider()
st.sidebar.subheader("Add a trip from a link")
st.sidebar.caption("Paste a tour-package page from any operator. FinePrint scrapes it now, indexes it for this "
                   "visit only, and answers from it with citations. Sites that block automated readers, forbid it in "
                   "robots.txt, or load their text with JavaScript are refused with the reason.")
pages = st.session_state.setdefault("live_pages", [])
with st.sidebar.form("add_link", clear_on_submit=True):
    link = st.text_input("Trip page link", placeholder="https://www.intrepidtravel.com/…")
    add = st.form_submit_button("Scrape and index")
if add and link.strip():
    from fineprint.live import ScrapeError, embed_page, scrape

    if len(pages) >= config.LIVE_PAGE_LIMIT:
        st.sidebar.warning(f"Up to {config.LIVE_PAGE_LIMIT} added pages per visit. Remove one first.")
    else:
        try:
            with st.sidebar.status("Checking robots.txt, fetching and indexing…") as box:
                page = embed_page(scrape(link))
                if any(p.package_id == page.package_id for p in pages):
                    box.update(label="That page is already added.", state="complete")
                else:
                    pages.append(page)
                    box.update(label=f"Added: {page.title} ({len(page.chunks)} passages)", state="complete")
        except ScrapeError as exc:
            st.sidebar.error(str(exc))
        except Exception as exc:  # never crash the app on a bad page
            st.sidebar.error(f"Couldn't read that page ({type(exc).__name__}).")
st.sidebar.subheader("Add your own documents")
st.sidebar.caption("Upload trip documents you have (an operator's itinerary PDF, booking terms, a quote in Word, "
                   "notes). FinePrint reads them in memory for this visit only, never saves them, and answers from "
                   "them with citations. PDF, Word (.docx), .txt, .md or saved .html; scanned PDFs can't be read.")
with st.sidebar.form("add_docs", clear_on_submit=True):
    files = st.file_uploader("Documents", type=["pdf", "docx", "txt", "md", "html", "htm"],
                             accept_multiple_files=True, label_visibility="collapsed")
    upload = st.form_submit_button("Read and index")
if upload and files:
    from fineprint.live import ScrapeError, embed_page
    from fineprint.upload import read_upload

    for f in files:
        if len(pages) >= config.LIVE_PAGE_LIMIT:
            st.sidebar.warning(f"Up to {config.LIVE_PAGE_LIMIT} added pages and documents per visit. "
                               f"Skipped {f.name}; remove one first.")
            continue
        try:
            with st.sidebar.status(f"Reading {f.name}…") as box:
                page = read_upload(f.name, f.getvalue())
                if any(p.package_id == page.package_id for p in pages):
                    box.update(label=f"{f.name} is already added.", state="complete")
                else:
                    pages.append(embed_page(page))
                    box.update(label=f"Added: {f.name} ({len(page.chunks)} passages)", state="complete")
        except ScrapeError as exc:
            st.sidebar.error(str(exc))
        except Exception as exc:  # never crash the app on a bad file
            st.sidebar.error(f"Couldn't read {f.name} ({type(exc).__name__}).")
for i, pg in enumerate(list(pages)):
    c1, c2 = st.sidebar.columns([5, 1])
    where = (f"📄 {pg.filename}" if pg.filename else f"[{pg.url[:45]}…]({pg.url})")
    c1.caption(f"**{pg.title}**  \n{len(pg.chunks)} passages · {where}")
    if c2.button("✕", key=f"rm{pg.package_id}", help="Remove this page"):
        pages.remove(pg)
        st.rerun()
st.sidebar.divider()
with st.sidebar.expander("How FinePrint answers", expanded=False):
    st.markdown("1. **Scope rules**: bookings, live prices, availability and visa decisions are refused at once.\n"
                "2. **Hybrid search**: meaning (embeddings) + exact words (BM25) find the best passages.\n"
                "3. **Relevance floor**: if nothing is close enough, it says so instead of guessing.\n"
                "4. **Grounded answer**: Gemini may only use the passages, and must cite them.\n"
                "5. **Citation check**: an answer that cites nothing real is withheld.")
st.sidebar.markdown(f"**Corpus:** {len(registry)} packages, {n_chunks:,} passages  \n"
                    f"**Retrieval:** bge-small + BM25"
                    f"{' → bge-reranker' if config.RERANK_MODEL else ''}, top {config.FINAL_TOP_K}  \n"
                    f"**Model:** `{config.GEMINI_MODEL}` · prompt `{config.PROMPT_VERSION}`")
if config.CLOUD_LITE and not config.RERANK_MODEL:
    st.sidebar.caption("Cloud version: the reranker is off to fit free hosting memory, so retrieval is slightly "
                       "weaker than the evaluated system (which runs locally with it).")
if config.SESSION_QUESTION_LIMIT:
    st.sidebar.caption(f"Public demo: up to {config.SESSION_QUESTION_LIMIT} questions per visit (shared free API quota).")
if not config.GEMINI_API_KEY:
    st.sidebar.warning("No GEMINI_API_KEY (in .env locally, or in the app's Secrets in the cloud): retrieval still "
                       "works and sources are shown, but no answer is generated.")

# ---------- main ----------
st.markdown(f"""
<div class="fp-hero">
  <div class="fp-eyebrow">FinePrint Travel · grounded trip Q&amp;A</div>
  <h1>What does this trip really include?</h1>
  <p>Answers come only from the indexed Intrepid package pages and booking conditions, or from trip pages and
  documents you add yourself (sidebar). If the documents don't say, FinePrint says so instead of guessing. Always confirm with the
  operator before booking.</p>
  <div class="fp-stats">
    <span class="fp-stat">🧳 {len(registry)} trips</span>
    <span class="fp-stat">📄 {n_chunks:,} passages</span>
    <span class="fp-stat">🔗 every answer cited</span>
    <span class="fp-stat">🚫 no guessing</span>
  </div>
</div>
""", unsafe_allow_html=True)

linked = st.query_params.get("q", "")  # shareable link: ?q=<question> asks it on load
if "question" not in st.session_state:
    st.session_state.question = linked
st.markdown('<div class="fp-label">Try an example</div>', unsafe_allow_html=True)
cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 3].button(ex, key=f"ex{i}", use_container_width=True):
        st.session_state.question = ex

source_mode = "indexed"
if pages:
    source_mode = st.radio("Answer from", ["indexed", "links"], horizontal=True,
                           format_func={"indexed": f"Indexed trips ({len(registry)})",
                                        "links": f"Pages and documents you added ({len(pages)})"}.get, index=1)

with st.form("ask"):
    question = st.text_input("Your question", key="question", placeholder="e.g. Are internal flights included on India South & North?")
    submitted = st.form_submit_button("Ask", type="primary")
if linked and not st.session_state.get("linked_done"):
    st.session_state.linked_done = True
    question, submitted = linked, True

if submitted and not question.strip():
    st.info("Type a question or pick an example above.")
elif submitted and config.SESSION_QUESTION_LIMIT and st.session_state.get("asked", 0) >= config.SESSION_QUESTION_LIMIT:
    st.warning(f"**Question limit reached** ({config.SESSION_QUESTION_LIMIT} per visit). This public demo runs on a "
               "free API quota shared by everyone; please come back later.")
elif submitted:
    from fineprint.generate import answer

    st.session_state.asked = st.session_state.get("asked", 0) + 1
    with st.spinner("Searching the trip documents and checking the evidence…"):
        if source_mode == "links":
            from fineprint.live import retrieve_live
            op_url = next((p.url for p in pages if p.url), "the operator named in your documents")
            ans = answer(question, retrieval=retrieve_live(question, pages), operator_url=op_url)
        else:
            ans = answer(question, selected or None)

    icon, title = STATUS_STYLE[ans.status]
    with st.container(border=True):
        st.markdown(f'<span class="fp-status fp-{ans.status}">{icon} {title}</span>', unsafe_allow_html=True)
        st.markdown(f"**Q:** {question}")
        if ans.status == "error":
            if ans.reason == "rate_limit":
                st.write("The free Gemini quota is used up for now. The passages FinePrint found are below; try again later.")
            elif ans.reason == "missing_key":
                st.write("No Gemini API key is configured. Here is what retrieval found:")
            else:
                st.write(ans.text)
        else:
            st.markdown(ans.text)
            if ans.status == "declined":
                st.caption("Why: " + DECLINE_REASON.get(ans.reason, ans.reason))

    ret = ans.retrieval
    if ret:
        meta = []
        if source_mode == "links":
            meta.append("searched what you added: " + ", ".join(p.filename or p.title for p in pages))
        elif ret.detected:
            meta.append("detected trip: " + ", ".join(registry[p]["package_name"] for p in ret.detected))
        elif ret.package_ids:
            meta.append("searched: " + ", ".join(registry[p]["package_name"] for p in ret.package_ids if p in registry))
        else:
            meta.append("searched all packages")
        meta.append(f"best similarity {ret.best_similarity:.2f}")
        meta.append(f"{ans.latency_s:.1f}s")
        chips(meta)

        if ret.hits and ans.reason != "low_relevance":
            cited_ids = {h.chunk.chunk_id for h in ans.cited}
            st.subheader(f"Sources · {len(cited_ids)} cited of {len(ret.hits)} retrieved")
            st.caption("✅ = cited in the answer. Expand any passage to read the exact text.")
            for i, h in enumerate(ret.hits, start=1):
                source_card(i, h, h.chunk.chunk_id in cited_ids)
