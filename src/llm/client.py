"""LLM access for the agent and for systems A and B.

One small interface so the rest of the code does not depend on a provider:

    llm = make_llm()                      # AnthropicLLM if ANTHROPIC_API_KEY is set, else None
    res = llm.complete(system, user)      # LLMResult(text, tokens, latency, ...)

The agent works without an LLM (deterministic composer); the LLM is used to rewrite
weak queries and to write the cited explanation. `ScriptedLLM` is for tests and
never talks to a network.

Nothing here is tested against the live API: no API key was available during
development (see README, Limitations).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Protocol

DEFAULT_MODEL = "claude-opus-5-6"

# USD per million tokens (input, output). Used only for the cost column; check current prices.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-6": (4.0, 20.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.0, 40.0),
}


class LLMError(RuntimeError):
    """The model call failed (network, auth, rate limit, bad request)."""


class LLMRefusal(LLMError):
    """The model declined to answer (stop_reason == 'refusal')."""


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    model: str = ""
    stop_reason: str | None = None

    @property
    def cost_usd(self) -> float | None:
        price = PRICES_PER_MTOK.get(self.model)
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1e6


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> LLMResult: ...


class AnthropicLLM:
    """Claude through the official `anthropic` SDK (Messages API, no tools).

    Model comes from LLM_MODEL (default claude-opus-5-6). Effort defaults to "low" because the
    tasks are short and structured; set LLM_EFFORT to change it, or to "" to leave it unset.
    The SDK already retries transient errors, so there is no retry loop here."""

    def __init__(self, model: str | None = None, effort: str | None = None, client=None, timeout: float = 60.0):
        self.model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
        env_effort = os.getenv("LLM_EFFORT")
        self.effort = effort if effort is not None else (env_effort if env_effort is not None else "low")
        if client is None:
            import anthropic
            client = anthropic.Anthropic(timeout=timeout)
        self.client = client

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> LLMResult:
        import anthropic

        kwargs = dict(
            model=self.model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
        )
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        t0 = time.perf_counter()
        try:
            resp = self.client.messages.create(**kwargs)
        except anthropic.APIStatusError as e:
            raise LLMError(f"API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"network error: {e}") from e
        latency = time.perf_counter() - t0
        if resp.stop_reason == "refusal":
            raise LLMRefusal("the model declined to answer")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        usage = getattr(resp, "usage", None)
        return LLMResult(
            text=text,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            latency_s=latency, model=self.model, stop_reason=resp.stop_reason,
        )


class ScriptedLLM:
    """Test double. `script` is a list of replies (used in order) or a function (system, user) -> str."""

    def __init__(self, script: list[str] | Callable[[str, str], str], model: str = "scripted"):
        self.model = model
        self._script = script
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> LLMResult:
        self.calls.append((system, user))
        if callable(self._script):
            text = self._script(system, user)
        else:
            if not self._script:
                raise LLMError("scripted LLM ran out of replies")
            text = self._script.pop(0)
        return LLMResult(text=text, input_tokens=len(system + user) // 4, output_tokens=len(text) // 4,
                         latency_s=0.0, model=self.model, stop_reason="end_turn")


def make_llm(mode: str | None = None) -> LLMClient | None:
    """mode: 'anthropic', 'none' or 'auto' (default; SCAMTRACE_LLM overrides).
    'auto' uses Claude only when ANTHROPIC_API_KEY is set."""
    mode = (mode or os.getenv("SCAMTRACE_LLM") or "auto").lower()
    if mode == "none":
        return None
    if mode == "anthropic" or (mode == "auto" and os.getenv("ANTHROPIC_API_KEY")):
        return AnthropicLLM()
    return None
