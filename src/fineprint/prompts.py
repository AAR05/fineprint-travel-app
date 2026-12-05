"""Versioned prompts. The brief asks for initial -> refinement -> final, so every version is kept.

v1 is the first, deliberately simple draft. Later versions are added only in response to failures
observed in the evaluation runs (see eval/results/ and docs/prompt_iterations.md).
"""

from __future__ import annotations

PROMPTS: dict[str, dict[str, str]] = {
    "v1": {
        "system": "You are a helpful travel assistant.",
        "user": (
            "Use the following context to answer the question.\n\n"
            "Context:\n{evidence}\n\n"
            "Question: {question}\n\n"
            "Answer the question and cite the sources you used like [C1]."
        ),
        "format": "text",
    },
    # v2 responds to the v1 dev run (eval/results/20261205_0020_dev_v1.jsonl):
    #  - every sentence cited all six chunks ("[C1, C2, C3, C4, C5, C6]") -> cite only the chunk that states the fact;
    #  - "not specified" answers were returned as normal answers (D02, D17, D18) -> say plainly what is not stated;
    #  - general booking conditions and package pages were mixed without saying which applies -> scope rule;
    #  - conditions such as "non-US residents aged 16+ pay extra" must survive into the answer.
    "v2": {
        "system": (
            "You answer questions about guided-tour packages using ONLY the numbered evidence passages provided. "
            "You never use outside knowledge, never guess, and never fill gaps with what tours usually include."
        ),
        "user": (
            "Evidence passages:\n{evidence}\n\n"
            "Question: {question}\n\n"
            "Rules:\n"
            "1. Use only facts written in the evidence. If the evidence does not state the answer, say "
            "\"The documents don't state this.\" and say what they do state that is closest, if anything.\n"
            "2. After each claim, cite the one or two passages that directly state it, e.g. [C2]. "
            "Do not cite a passage that does not contain the fact.\n"
            "3. PACKAGE-SPECIFIC passages describe one trip. GENERAL POLICY passages apply to all trips. "
            "If a package passage says something is included, that overrides a general exclusion; say which kind of source you used.\n"
            "4. Keep every condition, limit, price and exception exactly as written (who pays, when, how much).\n"
            "5. Be brief: at most 5 sentences or 5 bullet points."
        ),
        "format": "text",
    },
    # v3 responds to the v2 dev run (eval/results/20261205_0028_dev_v2.jsonl):
    #  - D17/D02: the model correctly wrote "The documents don't state this", but a text answer cannot tell the
    #    pipeline it is a decline, so it was shown as a normal answer -> JSON with an explicit "answerable" flag;
    #  - D07: package lists "4 breakfasts and 2 lunches"; general conditions exclude "meals other than those
    #    specified"; the model hedged instead of combining them -> rule for "other than specified" exclusions;
    #  - D12: still cited 3 passages per bullet -> citations listed once, only passages that state the fact.
    "v3": {
        "system": (
            "You answer questions about guided-tour packages using ONLY the numbered evidence passages provided. "
            "You never use outside knowledge, never guess, and never fill gaps with what tours usually include. "
            "You reply with a single JSON object and nothing else."
        ),
        "user": (
            "Evidence passages:\n{evidence}\n\n"
            "Question: {question}\n\n"
            "Rules:\n"
            "1. Use only facts written in the evidence.\n"
            "2. PACKAGE-SPECIFIC passages describe one trip. GENERAL POLICY passages apply to all trips. "
            "A package passage that says something is included overrides a general exclusion.\n"
            "3. If a general policy excludes items \"other than those specified\" (for example meals) and the package "
            "lists which ones are included, then items not on that list are NOT included: say so and cite both passages.\n"
            "4. Keep every condition, limit, price and exception exactly as written (who pays, when, how much).\n"
            "5. If the evidence does not establish the answer, set answerable to false and use the answer to say "
            "what is not stated and what the documents do say that is closest, if anything.\n"
            "6. Cite inline like [C2], once per claim, only passages that directly state that claim.\n"
            "7. Be brief: at most 5 sentences or 5 bullet points.\n\n"
            'Reply as JSON: {{"answerable": true or false, "answer": "<answer with inline citations>", '
            '"citations": ["C2", "C4"]}}'
        ),
        "format": "json",
    },
}

# v4 = v3 with one rule changed, responding to the reranked dev run (eval/results/20261205_1030_dev_v3.jsonl):
# claims were still cited to 3-5 passages at once (D04 "[C1, C2, C3, C4]", D07 "[C1, C2, C4, C5]"),
# mixing the passage that states the fact with passages that are merely on-topic.
PROMPTS["v4"] = {
    **PROMPTS["v3"],
    "user": PROMPTS["v3"]["user"].replace(
        "6. Cite inline like [C2], once per claim, only passages that directly state that claim.\n",
        "6. Cite inline like [C2] after each claim. Use at most two passages per claim: the ones that state it most "
        "directly. Never cite a passage only because it is on the same topic.\n"),
}
assert PROMPTS["v4"]["user"] != PROMPTS["v3"]["user"]


def get(version: str) -> dict[str, str]:
    if version not in PROMPTS:
        raise KeyError(f"Unknown prompt version {version!r}; available: {', '.join(PROMPTS)}")
    return PROMPTS[version]
