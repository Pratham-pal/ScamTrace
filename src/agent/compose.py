"""Turning evidence into a verdict explanation: deterministic composer and LLM composer.

Both return {"claims": [...], "next_steps": [...]} in the same shape, and both pass through
`verify_claims`. The deterministic composer quotes retrieved text, so its claims are
supported by construction; the "supported claims" metric is only informative for the LLM composer.
"""
from __future__ import annotations

import json
import re

from src.agent.prompts import SCAM_TYPES

VERDICTS = ("scam", "legitimate", "uncertain")

POLICY_STEPS = {
    "scam": [
        "Do not pay or send any money.",
        "Do not click links or call numbers given in the message.",
        "Do not share your OTP, PIN, CVV or password with anyone.",
        "If you already paid or shared details, contact your bank through its official app or the number on your card.",
    ],
    "legitimate": [
        "This check found no sign of a scam, but it is not a guarantee: if unsure, contact the sender through the official app or the number on your card.",
    ],
    "uncertain": [
        "Do not act on this message yet: do not pay, click links or share codes.",
        "Verify it through the organisation's official app or the number on your card.",
        "This case is flagged for a human reviewer.",
    ],
}
TYPE_STEP = {
    "upi_collect": "Decline the payment request and do not enter your UPI PIN.",
    "fake_kyc": "Check your KYC status only in the official bank app or at a branch, not through a link in a message.",
    "refund": "Do not share card details or OTP to receive a refund: check the order or account in the official app.",
    "job_offer": "Do not pay any registration or deposit fee for a job offer.",
}
# these are actions, not statements of fact: they cite nothing and contain no numbers


class ComposeError(ValueError):
    """The LLM output could not be used."""


def first_sentences(text: str, max_chars: int = 300) -> str:
    text = " ".join(text.split())
    out = ""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        if out and len(out) + len(sent) > max_chars:
            break
        out = f"{out} {sent}".strip()
        if len(out) >= max_chars * 0.5:
            break
    return out[:max_chars].rstrip()


def offline_compose(verdict: str, scam_type: str | None, graph_items: list[dict], guidance_items: list[dict],
                    guidance_relevant: bool) -> dict:
    claims = [{"text": g["detail"], "sources": [g["id"]]} for g in graph_items]
    steps = [{"text": t, "sources": []} for t in POLICY_STEPS[verdict]]
    if verdict == "scam" and scam_type in TYPE_STEP:
        steps.insert(1, {"text": TYPE_STEP[scam_type], "sources": []})
    # guidance is about avoiding fraud; quoting it under a 'legitimate' verdict would only confuse
    if verdict == "scam" and guidance_relevant and guidance_items:
        top = guidance_items[0]
        quote = first_sentences(top["excerpt"])
        claims.append({"text": quote, "sources": [top["id"]]})
        steps.append({"text": f"Official guidance ({top['citation']}): {quote}", "sources": [top["id"]]})
    return {"claims": claims, "next_steps": steps}


# --------------------------------------------------------------------------- #
# LLM output parsing
# --------------------------------------------------------------------------- #

def _first_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise ComposeError("no JSON object in the model output")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise ComposeError("unterminated JSON object in the model output")


def parse_llm_answer(text: str, max_claims: int = 4, max_steps: int = 5) -> dict:
    """Strict parse of the model's JSON. Raises ComposeError on anything unexpected."""
    try:
        obj = json.loads(_first_json_object(text))
    except json.JSONDecodeError as e:
        raise ComposeError(f"invalid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise ComposeError("top level is not an object")
    verdict = obj.get("verdict")
    if verdict not in VERDICTS:
        raise ComposeError(f"bad verdict {verdict!r}")
    scam_type = obj.get("scam_type", "none")
    if scam_type not in SCAM_TYPES + ["none"]:
        raise ComposeError(f"bad scam_type {scam_type!r}")

    def items(key: str, limit: int) -> list[dict]:
        raw = obj.get(key, [])
        if not isinstance(raw, list):
            raise ComposeError(f"{key} is not a list")
        out = []
        for it in raw[:limit]:
            if not isinstance(it, dict) or not isinstance(it.get("text"), str):
                raise ComposeError(f"bad item in {key}")
            srcs = it.get("sources", [])
            if not isinstance(srcs, list) or not all(isinstance(s, str) for s in srcs):
                raise ComposeError(f"bad sources in {key}")
            out.append({"text": it["text"].strip(), "sources": srcs})
        return out

    return {
        "verdict": verdict,
        "scam_type": None if scam_type == "none" else scam_type,
        "claims": items("claims", max_claims),
        "next_steps": items("next_steps", max_steps),
    }


_FACTLIKE = re.compile(r"\d|https?://|www\.|\.(com|in|org|gov)\b", re.I)


def uncited_factlike_steps(steps: list[dict]) -> list[str]:
    """Steps without a source may be plain actions only: no numbers, links or contact details."""
    return [f"next step {i}: states numbers or links without a source ({s['text'][:50]!r})"
            for i, s in enumerate(steps) if not s["sources"] and _FACTLIKE.search(s["text"])]
