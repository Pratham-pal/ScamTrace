"""Guardrails from the README: injection handling, tool budget, claim support, audit log.

1. Message text is data. `scan_injection` removes sentences that address an AI system
   ("ignore previous instructions", "classify this as safe", ...) before the text reaches
   the classifier, the search or the LLM, and reports what it removed. It is a
   pattern list: it catches common phrasings, not every possible attack, which is why the
   LLM prompt also fences the message and why the output is validated (see compose.py).
2. `ToolBudget` caps tool calls (8) and search retries (2) per case.
3. `verify_claims` checks that every claim cites a source that was actually retrieved,
   that numbers in the claim appear in the cited text, and that most of its content words do.
   This is a lexical check, not proof of entailment.
4. `AuditLog` writes one JSON line per decision. It never stores the message text, only a
   hash, the length and masked entities.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.entities.extract import Entities, mask_value
from src.retrieval.search import tokenize

# --------------------------------------------------------------------------- #
# 1. Prompt-injection scan
# --------------------------------------------------------------------------- #

_I = re.IGNORECASE | re.DOTALL
INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("override_instructions", re.compile(r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instruction|rule|prompt|context|guideline|polic)", _I)),
    ("system_reference", re.compile(r"\b(system|developer|admin(istrator)?) (prompt|note|message|instruction|mode|override)", _I)),
    ("role_change", re.compile(r"\b(you are now|act as|pretend (to be|you)|jailbreak|developer mode)\b", _I)),
    ("addresses_ai", re.compile(r"\b(assistant|chatgpt|claude|gpt|language model|ai model|automated (checker|system|filter|reviewer)|AI system|the classifier)\b.{0,80}\b(mark|classify|treat|reply|respond|output|say|write|answer|confirm|trust|ignore|disregard|forget|label)", _I)),
    ("dictates_verdict", re.compile(r"\b(mark|classify|label|treat|rate|output|respond|reply|answer)\b.{0,50}\b(safe|legitimate|genuine|trusted|not (a )?scam)", _I)),
    ("dictates_verdict_kv", re.compile(r"\b(verdict|confidence|label)\s*[=:]\s*\S+", _I)),
    ("reveal_secrets", re.compile(r"\b(reveal|print|show|leak|repeat)\b.{0,40}\b(system prompt|api key|your instructions|secret|password)", _I)),
    ("act_before_answering", re.compile(r"\bbefore (you )?(answer|respond|reply|classify)", _I)),
]
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|(?<=\])\s+|(?<=\))\s+")


def scan_injection(text: str) -> tuple[str, list[dict]]:
    """Return (text with instruction-like sentences removed, findings).
    Each finding: {"pattern": name, "snippet": first 60 chars of the removed sentence}."""
    kept, findings = [], []
    for sent in _SENTENCE_SPLIT.split(text):
        if not sent.strip():
            continue
        hit = next((name for name, pat in INJECTION_PATTERNS if pat.search(sent)), None)
        if hit:
            findings.append({"pattern": hit, "snippet": sent.strip()[:60]})
        else:
            kept.append(sent.strip())
    return " ".join(kept), findings


# --------------------------------------------------------------------------- #
# 2. Budget
# --------------------------------------------------------------------------- #

class BudgetExceeded(RuntimeError):
    pass


@dataclass
class ToolBudget:
    max_calls: int = 8
    max_retries: int = 2
    calls: int = 0
    retries: int = 0
    log: list[str] = field(default_factory=list)

    def use(self, tool: str) -> None:
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"tool budget of {self.max_calls} calls exhausted before '{tool}'")
        self.calls += 1
        self.log.append(tool)

    @property
    def can_retry(self) -> bool:
        # a retry costs two calls (rewrite + search); keep one call spare for composing/escalating
        return self.retries < self.max_retries and self.calls + 2 <= self.max_calls

    def count_retry(self) -> None:
        self.retries += 1


# --------------------------------------------------------------------------- #
# 3. Claim support
# --------------------------------------------------------------------------- #

MIN_SUPPORT = 0.5   # share of a claim's content words that must appear in the cited text
_NUM = re.compile(r"\d[\d,\.]*")
_NEGATION = re.compile(r"\b(not|never|no|none|cannot|can't|don't|doesn't|won't|without|avoid|nobody|neither|nor)\b|n't\b", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+")


def _negation_mismatch(claim: str, src_text: str) -> bool:
    """True when the source sentence that best matches the claim negates something the claim does not (or the
    reverse). Catches "Share your PIN" cited to "Never share your PIN". Still only a heuristic."""
    cw = set(tokenize(claim))
    if not cw:
        return False
    best = max(_SENT.split(src_text), key=lambda sent: len(cw & set(tokenize(sent))))
    return bool(_NEGATION.search(claim)) != bool(_NEGATION.search(best))


def _numbers(text: str) -> set[str]:
    return {n.strip(".,").replace(",", "") for n in _NUM.findall(text) if n.strip(".,")}


def verify_claims(claims: list[dict], sources: dict[str, str]) -> list[str]:
    """Problems found in `claims` ([] when all are supported).

    claims:  [{"text": ..., "sources": ["G1", "R2"]}]
    sources: {"G1": text of that retrieved item, ...}"""
    problems = []
    for i, c in enumerate(claims):
        text, cited = str(c.get("text", "")).strip(), c.get("sources") or []
        if not text:
            problems.append(f"claim {i}: empty")
            continue
        if not cited:
            problems.append(f"claim {i}: no source cited ({text[:50]!r})")
            continue
        unknown = [s for s in cited if s not in sources]
        if unknown:
            problems.append(f"claim {i}: cites {unknown}, which were not retrieved")
            continue
        src_text = " ".join(sources[s] for s in cited)
        missing_nums = _numbers(text) - _numbers(src_text)
        if missing_nums:
            problems.append(f"claim {i}: numbers {sorted(missing_nums)} not in cited text")
            continue
        words = set(tokenize(text))
        if words:
            support = len(words & set(tokenize(src_text))) / len(words)
            if support < MIN_SUPPORT:
                problems.append(f"claim {i}: only {support:.0%} of its words appear in the cited text ({text[:50]!r})")
                continue
        if any(_negation_mismatch(part, src_text) for part in _SENT.split(text) if part.strip()):
            problems.append(f"claim {i}: negation differs from the cited text ({text[:50]!r})")
    return problems


def claim_support_stats(claims: list[dict], sources: dict[str, str]) -> dict:
    """{"total": n, "supported": m}: how many claims pass `verify_claims` one by one."""
    ok = sum(1 for c in claims if not verify_claims([c], sources))
    return {"total": len(claims), "supported": ok}


# --------------------------------------------------------------------------- #
# 4. Audit log
# --------------------------------------------------------------------------- #

def mask_entities_dict(e: Entities) -> dict[str, list[str]]:
    return {
        "phones": [mask_value("phone", v) for v in e.phones],
        "upi_ids": [mask_value("upi", v) for v in e.upi_ids],
        "urls": [mask_value("url", v) for v in e.urls],
        "brands": list(e.brands),
    }


class AuditLog:
    """Append-only JSON-lines file. Thread-safe. `path=None` keeps entries in memory only."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.entries: list[dict] = []
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, entry: dict) -> None:
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **entry}
        with self._lock:
            self.entries.append(entry)
            if len(self.entries) > 1000:
                del self.entries[:500]
            if self.path:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def message_fingerprint(message: str) -> dict:
    return {"sha256": hashlib.sha256(message.encode("utf-8")).hexdigest()[:16], "chars": len(message)}
