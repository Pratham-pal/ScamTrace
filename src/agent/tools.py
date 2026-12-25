"""The agent's five tools (README section 5). Each call is counted against the budget and traced.

    classify_message   scam type and calibrated probability
    lookup_entities    linked cases from the graph
    search_guidance    relevant official guidance
    rewrite_query      improve a weak search
    escalate           send the case to a human

None of them opens a link or sends the message anywhere except `rewrite_query` when an LLM is
configured (it receives the message with phone numbers, UPI IDs and links masked).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from src.agent.guardrails import ToolBudget
from src.agent.prompts import REWRITE_SYSTEM, fence
from src.entities.extract import Entities, mask_entities
from src.graph.store import GraphStore
from src.llm.client import LLMClient, LLMError, LLMResult
from src.retrieval.context import graph_items_for, guidance_items_for, linked_cases_for
from src.retrieval.search import GuidanceIndex

# Fixed a priori (not tuned): keyword queries per scam type, then a generic reporting query.
TYPE_QUERIES = {
    "fake_kyc": "KYC update fraud fake link do not share OTP PIN card details",
    "refund": "refund fraud fake customer care do not share OTP card details",
    "job_offer": "fake job offer registration fee advance payment fraud",
    "upi_collect": "UPI collect request fraud do not enter PIN to receive money",
    "other_scam": "phishing vishing fraud calls messages lottery precautions",
    "legitimate": "precautions digital payments safe banking",
}
RETRY_SUFFIX = ["what to do precautions", "report complaint steps after fraud"]
WINDOW_WORDS = 60


@dataclass
class Toolbox:
    graph: GraphStore | None
    index: GuidanceIndex | None
    classifier: object
    link_types: tuple[str, ...]
    budget: ToolBudget
    llm: LLMClient | None = None
    k: int = 3
    search_method: str = "hybrid"
    trace: list[dict] = field(default_factory=list)
    llm_calls: list[LLMResult] = field(default_factory=list)

    def _record(self, tool: str, t0: float, **info) -> None:
        self.trace.append({"tool": tool, "ms": round((time.perf_counter() - t0) * 1000, 1), **info})

    # 1 ------------------------------------------------------------------ #
    def classify_message(self, text: str) -> dict:
        self.budget.use("classify_message")
        t0 = time.perf_counter()
        out = self._classify_windows(text)
        p_legit = out["probabilities"].get("legitimate", 0.0)
        scam_probs = {k: v for k, v in out["probabilities"].items() if k != "legitimate"}
        top_scam = max(scam_probs, key=scam_probs.get)
        res = {**out, "p_scam": 1.0 - p_legit, "top_scam_type": top_scam, "top_scam_type_prob": scam_probs[top_scam]}
        self._record("classify_message", t0, label=out["label"], p_scam=round(res["p_scam"], 3))
        return res

    def _classify_windows(self, text: str) -> dict:
        """The classifier reads only its first 128 tokens, so a scam hidden behind benign padding would be
        missed. Long texts are therefore cut into overlapping windows of WINDOW_WORDS words and the window
        with the highest P(scam) decides."""
        words = text.split()
        if len(words) <= WINDOW_WORDS:
            return self.classifier.classify(text)
        step = WINDOW_WORDS // 2
        windows = [" ".join(words[i:i + WINDOW_WORDS]) for i in range(0, max(1, len(words) - step), step)]
        outs = [self.classifier.classify(w) for w in windows]
        return max(outs, key=lambda o: 1.0 - o["probabilities"].get("legitimate", 0.0))

    # 2 ------------------------------------------------------------------ #
    def lookup_entities(self, entities: Entities) -> tuple[list[dict], list[dict]]:
        self.budget.use("lookup_entities")
        t0 = time.perf_counter()
        items = graph_items_for(self.graph, entities, self.link_types)
        linked = linked_cases_for(self.graph, entities, self.link_types)
        self._record("lookup_entities", t0, linked_cases=len(linked))
        return items, linked

    # 3 ------------------------------------------------------------------ #
    def search_guidance(self, query: str) -> tuple[list[dict], float | None]:
        self.budget.use("search_guidance")
        t0 = time.perf_counter()
        items, top = guidance_items_for(self.index, query, self.k, self.search_method)
        self._record("search_guidance", t0, top_cosine=None if top is None else round(top, 3))
        return items, top

    # 4 ------------------------------------------------------------------ #
    def rewrite_query(self, text: str, scam_type: str, attempt: int) -> str:
        """attempt = 1 or 2. Without an LLM: keyword query for the scam type (+ a fixed suffix)."""
        self.budget.use("rewrite_query")
        t0 = time.perf_counter()
        query, how = None, "rules"
        if self.llm is not None:
            try:
                user = f"Scam type guess: {scam_type}\nAttempt {attempt}: the previous search found little relevant guidance.\n{fence(mask_entities(text))}"
                res = self.llm.complete(REWRITE_SYSTEM, user, max_tokens=1500)
                self.llm_calls.append(res)
                cand = " ".join(res.text.split())
                if 3 <= len(cand.split()) <= 40:
                    query, how = cand, "llm"
            except LLMError:
                pass
        if query is None:
            base = TYPE_QUERIES.get(scam_type, TYPE_QUERIES["other_scam"])
            query = f"{base} {RETRY_SUFFIX[min(attempt, len(RETRY_SUFFIX)) - 1]}"
        self._record("rewrite_query", t0, how=how, attempt=attempt)
        return query

    # 5 ------------------------------------------------------------------ #
    def escalate(self, reason: str) -> dict:
        # escalation must always be possible, even when the call budget is spent
        t0 = time.perf_counter()
        self.budget.log.append("escalate")
        self._record("escalate", t0, reason=reason)
        return {"needs_human_review": True, "reason": reason}
