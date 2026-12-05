# FinePrint Travel (cloud demo)

Ask what an Intrepid Travel tour package really includes. Every answer comes only from the operator's published
package pages and booking conditions (retrieved 4 Dec 2026), with the exact source passage shown. If the documents
don't say, FinePrint says so instead of guessing.

**Two ways to get data in:**
1. **Indexed corpus:** Intrepid trip pages and booking conditions, scraped from the operator's public site and
   prebuilt into a ChromaDB + BM25 index.
2. **Add a trip from a link (live scraping):** paste a tour-package page from any operator. The app checks the
   site's robots.txt, fetches the page with an honest User-Agent, chunks and embeds it, and answers from it with
   citations, for that visit only. Sites that block automated readers, forbid it in robots.txt (for example
   MakeMyTrip's `/holidays/` package pages) or load their text with JavaScript are refused with the reason;
   blocks are never bypassed. MakeMyTrip's destination package pages, which it allows, do work.

This repository holds only what the hosted app needs: the app code, the indexed passages and the prebuilt
ChromaDB index. It is generated from the main project by `scripts/deploy_streamlit_cloud.py`; don't edit it by hand.

**Cloud version differences:** the cross-encoder reranker is switched off to fit free hosting memory (the evaluated
system runs locally with it), and each visit is limited to 15 questions because the app runs on a shared free
Gemini quota.

Pipeline: section-based chunks → bge-small-en-v1.5 (ChromaDB) + BM25 → Reciprocal Rank Fusion → top 6 passages →
Gemini 3.5 Flash-Lite (JSON answer with citations, or a decline).

Coursework project ("Origins of Artificial Intelligence and Chatbot Making"). Not affiliated with Intrepid Travel.
Answers reflect a document snapshot; always confirm with the operator before booking.
