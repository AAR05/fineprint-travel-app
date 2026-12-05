"""Question -> scope guard -> retrieval -> relevance floor -> grounded LLM answer -> citation check."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from . import config, prompts
from .retrieve import Hit, Retrieval, retrieve

OPERATOR_URL = "https://www.intrepidtravel.com/us"

# Product boundaries: things the indexed documents can never answer reliably.
OUT_OF_SCOPE = [
    # Requests for the assistant to act ("book me", "can you reserve", "please cancel my...").
    # Not "can Intrepid book X?", which asks whether a service exists and is answerable from the documents.
    (re.compile(r"\b(book|reserve|cancel)\s+(me|us|my|our)\b|\b(can|could|will|would)\s+you\s+(book|reserve|cancel)\b"
                r"|\bplease\s+(book|reserve|cancel)\b", re.I),
     "I can't make or change bookings."),
    (re.compile(r"\b(seats?|spots?|places?) (left|available|free)\b|\bsold out\b|\bavailability\b|\bstill running\b", re.I),
     "I don't have live availability or departure information."),
    (re.compile(r"\btotal (trip |holiday |tour )?(cost|price)\b|\bcheapest\b|\b(price|cost) of the (trip|tour|package)\b"
                r"|\bhow much (is|does|are) (the |this |a )?(trip|tour|package)\b|\bhow much is [a-z' ]+ in (january|february|march|april|may|june|july|august|september|october|november|december)\b", re.I),
     "I don't have live trip prices and I can't calculate a total trip cost."),
    (re.compile(r"\bdo i (need|require) a visa\b|\bam i eligible\b|\bcan i (enter|get into)\b", re.I),
     "I can't decide visa or entry eligibility for you."),
]


@dataclass
class Answer:
    question: str
    status: str                      # "answered" | "declined" | "error"
    text: str
    reason: str = ""                 # why declined / which error
    cited: list[Hit] = field(default_factory=list)
    retrieval: Retrieval | None = None
    prompt_version: str = ""
    model: str = ""
    latency_s: float = 0.0
    raw: str = ""                    # raw model output, for evaluation logs


def scope_check(question: str) -> str | None:
    for pattern, message in OUT_OF_SCOPE:
        if pattern.search(question):
            return message
    return None


def evidence_block(hits: list[Hit]) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        c = h.chunk
        scope = f"PACKAGE-SPECIFIC: {c.package_name}" if c.package_id else "GENERAL POLICY (applies to all trips unless the trip's own documents say otherwise)"
        parts.append(f"[C{i}] ({scope}; source: {c.source_title}; section: {c.section})\n{c.body}")
    return "\n\n".join(parts)


class LLMError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind  # "missing_key" | "rate_limit" | "unavailable" | "bad_output"


def call_gemini(system: str, user: str, json_mode: bool) -> str:
    if not config.GEMINI_API_KEY:
        raise LLMError("missing_key", "GEMINI_API_KEY is not set (add it to .env).")
    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    cfg = dict(system_instruction=system, temperature=0.0, max_output_tokens=config.MAX_OUTPUT_TOKENS)
    if json_mode:
        cfg["response_mime_type"] = "application/json"
    if "2.5-flash" in config.GEMINI_MODEL:
        cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)  # fast, deterministic-ish answers
    last: Exception | None = None
    for attempt in range(config.LLM_RETRIES + 1):
        try:
            resp = client.models.generate_content(model=config.GEMINI_MODEL, contents=user,
                                                  config=types.GenerateContentConfig(**cfg))
            if not resp.text:
                raise LLMError("bad_output", "The model returned an empty response.")
            return resp.text
        except errors.APIError as exc:
            last = exc
            if exc.code == 429:
                if attempt < config.LLM_RETRIES:
                    time.sleep(2 ** (attempt + 2))  # 4 s, 8 s: bounded backoff
                    continue
                raise LLMError("rate_limit", "The Gemini free-tier rate limit was reached. Try again in a minute.") from exc
            if exc.code and exc.code >= 500 and attempt < config.LLM_RETRIES:
                time.sleep(2)
                continue
            raise LLMError("unavailable", f"Gemini API error {exc.code}: {exc.message}") from exc
        except LLMError:
            raise
        except Exception as exc:  # network-level failures (dropped connection, timeout) are transient too
            last = exc
            if attempt < config.LLM_RETRIES:
                time.sleep(2)
                continue
            raise LLMError("unavailable", f"Could not reach Gemini ({type(exc).__name__}). Try again.") from exc
    raise LLMError("unavailable", str(last))


# Accepts [C1], [C1, C3] and [C1][C2]; models group citations even when told the single form.
CITE_GROUP = re.compile(r"\[\s*(C\d+(?:\s*[,;]\s*C?\d+)*)\s*\]")


def cited_numbers(text: str) -> set[int]:
    return {int(n) for group in CITE_GROUP.findall(text) for n in re.findall(r"\d+", group)}


def answer(question: str, package_ids: list[str] | None = None, prompt_version: str | None = None,
           retrieval: Retrieval | None = None, operator_url: str = OPERATOR_URL) -> Answer:
    """retrieval: pass one already made (pages a user added by link); otherwise the indexed corpus is searched."""
    version = prompt_version or config.PROMPT_VERSION
    question = question.strip()
    t0 = time.perf_counter()

    reason = scope_check(question)
    if reason:
        return Answer(question, "declined",
                      f"{reason} FinePrint only reports what the indexed trip documents say. "
                      f"Please check the operator's official site: {operator_url}",
                      reason="out_of_scope", prompt_version=version, latency_s=time.perf_counter() - t0)

    ret = retrieval if retrieval is not None else retrieve(question, package_ids)
    if not ret.hits or ret.best_similarity < config.MIN_RELEVANCE:
        return Answer(question, "declined",
                      "I couldn't find anything about this in the indexed trip documents, so I won't guess.",
                      reason="low_relevance", retrieval=ret, prompt_version=version, latency_s=time.perf_counter() - t0)

    p = prompts.get(version)
    user = p["user"].format(evidence=evidence_block(ret.hits), question=question)
    try:
        raw = call_gemini(p["system"], user, json_mode=p["format"] == "json")
    except LLMError as exc:
        return Answer(question, "error", str(exc), reason=exc.kind, retrieval=ret, prompt_version=version,
                      model=config.GEMINI_MODEL, latency_s=time.perf_counter() - t0)

    if p["format"] == "json":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return Answer(question, "error", "The model's answer could not be read, so it is not shown.",
                          reason="bad_output", retrieval=ret, prompt_version=version, model=config.GEMINI_MODEL,
                          latency_s=time.perf_counter() - t0, raw=raw)
        text = str(data.get("answer", "")).strip()
        answerable = bool(data.get("answerable", True))
        nums = {int(d) for x in data.get("citations", []) for d in re.findall(r"\d+", str(x))} | cited_numbers(text)
    else:
        text, answerable = raw.strip(), True
        nums = cited_numbers(text)

    valid = sorted(n for n in nums if 1 <= n <= len(ret.hits))
    cited = [ret.hits[n - 1] for n in valid]
    elapsed = time.perf_counter() - t0
    if not answerable:
        return Answer(question, "declined", text or "The indexed documents don't establish this.",
                      reason="not_in_evidence", cited=cited, retrieval=ret, prompt_version=version,
                      model=config.GEMINI_MODEL, latency_s=elapsed, raw=raw)
    if not cited:  # fail-safe: an answer with no verifiable source is not shown as an answer
        return Answer(question, "declined",
                      "I found related passages, but couldn't produce an answer backed by a specific source, so I won't guess.",
                      reason="no_valid_citation", retrieval=ret, prompt_version=version,
                      model=config.GEMINI_MODEL, latency_s=elapsed, raw=raw)
    return Answer(question, "answered", text, cited=cited, retrieval=ret, prompt_version=version,
                  model=config.GEMINI_MODEL, latency_s=elapsed, raw=raw)
