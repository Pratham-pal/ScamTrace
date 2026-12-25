"""Load everything the agent needs (classifier, graph, guidance index, confidence model, LLM)."""
from __future__ import annotations

import os
from pathlib import Path

from src.agent.agent import AgentConfig, ScamTraceAgent
from src.agent.confidence import ConfidenceModel
from src.agent.guardrails import AuditLog
from src.classifier.predict import ScamClassifier
from src.graph.load import build_graph
from src.llm.client import LLMClient, make_llm
from src.retrieval.search import GuidanceIndex

ROOT = Path(__file__).resolve().parents[2]
AUDIT_PATH = ROOT / "logs" / "audit.jsonl"


class Resources:
    """Heavy objects, loaded once and shared by several agents (e.g. the comparison systems)."""

    def __init__(self, graph_backend: str | None = None, need_confidence: bool = True):
        self.classifier = ScamClassifier.load("type")
        self.graph = build_graph(graph_backend or os.getenv("SCAMTRACE_GRAPH", "memory"))
        self.index = GuidanceIndex.load()
        self.conf = ConfidenceModel.load() if need_confidence else None

    def agent(self, config: AgentConfig | None = None, llm: LLMClient | None = None, audit: AuditLog | None = None) -> ScamTraceAgent:
        return ScamTraceAgent(self.classifier, self.graph, self.index, self.conf, llm=llm, config=config, audit=audit)


def load_agent(config: AgentConfig | None = None, llm_mode: str | None = None, audit_path: Path | str | None = AUDIT_PATH) -> ScamTraceAgent:
    res = Resources()
    return res.agent(config, make_llm(llm_mode), AuditLog(audit_path))
