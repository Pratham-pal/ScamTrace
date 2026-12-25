"""The LangGraph agent (README section 5/6 and the architecture diagram).

    prepare -> classify -> graph_lookup -> search -> assess --accept--> compose -> verify --ok--> finalize
                                                      |  retry                       |  not ok
                                                      v                              v
                                                   rewrite --> search             escalate -> finalize
                                                      (assess may also route to escalate)

Settings that switch parts off give the comparison systems in evaluation/run_systems.py:
    use_graph=False   classifier + RAG                       (no graph evidence)
    use_rag=False     classifier only
With an LLM configured, `compose` asks the model for a cited explanation; without one it uses the
deterministic composer. The learned confidence model, not the LLM, decides escalation.
"""
from __future__ import annotations

import operator
import time
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, StateGraph

from src.agent import compose as C
from src.agent.confidence import ConfidenceModel
from src.agent.guardrails import (AuditLog, BudgetExceeded, ToolBudget, claim_support_stats, mask_entities_dict,
                                  message_fingerprint, scan_injection, verify_claims)
from src.agent.prompts import COMPOSE_SYSTEM, compose_user
from src.agent.tools import Toolbox
from src.entities.extract import clean_text, extract_entities
from src.graph.store import GraphStore
from src.llm.client import LLMClient, LLMError, LLMResult
from src.retrieval.search import GuidanceIndex

MAX_MESSAGE_CHARS = 2000


@dataclass
class AgentConfig:
    use_graph: bool = True
    use_rag: bool = True
    use_llm: bool = True
    search_method: str = "hybrid"
    k: int = 3
    max_tool_calls: int = 8
    max_retries: int = 2
    link_types: tuple[str, ...] | None = None   # None: use the confidence model's
    name: str = "agent"


class AgentState(TypedDict, total=False):
    message: str
    text: str                  # sanitised text used by the classifier, search and LLM
    removed: list[dict]        # instruction-like sentences removed
    entities: Any
    cls: dict
    graph_items: list[dict]
    linked: list[dict]
    guidance: list[dict]
    guidance_top: float | None
    query: str
    p_scam: float
    confidence: float
    route: str
    verdict: str
    scam_type: str | None
    claims: list[dict]
    next_steps: list[dict]
    llm_answer: dict | None
    claim_stats: dict
    escalate_reason: str | None
    flags: Annotated[list[str], operator.add]
    run: Toolbox


class ScamTraceAgent:
    def __init__(self, classifier, graph: GraphStore | None, index: GuidanceIndex | None, conf: ConfidenceModel,
                 llm: LLMClient | None = None, config: AgentConfig | None = None, audit: AuditLog | None = None):
        self.classifier, self.graph, self.index, self.conf = classifier, graph, index, conf
        self.llm = llm
        self.config = config or AgentConfig()
        self.audit = audit or AuditLog(None)
        self._app = self._build()

    # ------------------------------------------------------------------ #
    # nodes
    # ------------------------------------------------------------------ #
    def _prepare(self, s: AgentState) -> dict:
        msg = s["message"]
        # entities come from the original text so that a link or UPI ID inside a removed sentence still counts
        entities = extract_entities(msg)
        text, removed = scan_injection(clean_text(msg))
        flags = ["injection_suspected"] if removed else []
        if not text:
            text = clean_text(msg)
            flags.append("only_instructions")
        return {"text": text, "removed": removed, "entities": entities, "flags": flags}

    def _classify(self, s: AgentState) -> dict:
        res = s["run"].classify_message(s["text"])
        return {"cls": res, "query": s["text"]}

    def _graph_lookup(self, s: AgentState) -> dict:
        if not self.config.use_graph or self.graph is None:
            return {"graph_items": [], "linked": []}
        items, linked = s["run"].lookup_entities(s["entities"])
        return {"graph_items": items, "linked": linked}

    def _search(self, s: AgentState) -> dict:
        if not self.config.use_rag or self.index is None:
            return {"guidance": [], "guidance_top": None}
        items, top = s["run"].search_guidance(s["query"])
        return {"guidance": items, "guidance_top": top}

    def _assess(self, s: AgentState) -> dict:
        p = self.conf.p_scam(s["cls"]["p_scam"], len({l["case_id"] for l in s.get("linked", [])}), s.get("guidance_top"))
        conf = self.conf.confidence(p)
        decision = self.conf.decide(conf)
        run = s["run"]
        if decision == "retry" and not (self.config.use_rag and run.budget.can_retry):
            decision = "escalate"
            reason = "confidence stayed between the thresholds and no search retries were left" if self.config.use_rag \
                else "confidence below the acceptance threshold"
        elif decision == "escalate":
            reason = "confidence below the lower threshold"
        else:
            reason = None
        flags = []
        if s["cls"]["p_scam"] < 0.5 and s.get("linked"):
            # README guardrail: conflicting evidence goes to human review (a link is a signal, not proof)
            flags.append("conflict_classifier_vs_graph")
            decision = "escalate"
            reason = (f"conflicting evidence: the wording looks legitimate but the message shares a phone number, UPI ID or link "
                      f"with {len({l['case_id'] for l in s['linked']})} earlier case(s)")
        return {"p_scam": p, "confidence": conf, "route": decision, "escalate_reason": reason, "flags": flags}

    def _rewrite(self, s: AgentState) -> dict:
        run = s["run"]
        run.budget.count_retry()
        stype = s["cls"]["top_scam_type"] if s["cls"]["p_scam"] >= 0.3 else "other_scam"
        query = run.rewrite_query(s["text"], stype, run.budget.retries)
        return {"query": query}

    def _top_type(self, s: AgentState) -> str | None:
        cls = s["cls"]
        stype = cls["top_scam_type"]
        linked_types = [l["scam_type"] for l in s.get("linked", []) if l.get("scam_type")]
        if linked_types and cls["top_scam_type_prob"] < 0.5:
            stype = max(set(linked_types), key=linked_types.count)
        return stype

    def _compose(self, s: AgentState) -> dict:
        verdict = "scam" if s["p_scam"] >= 0.5 else "legitimate"
        stype = self._top_type(s) if verdict == "scam" else None
        relevant = self.conf.guidance_is_relevant(s.get("guidance_top"))
        base = C.offline_compose(verdict, stype, s.get("graph_items", []), s.get("guidance", []), relevant)
        out: dict = {"verdict": verdict, "scam_type": stype, **base, "llm_answer": None}
        run = s["run"]
        if self.llm is not None and self.config.use_llm:
            evidence = self._evidence_text(s, relevant)
            c = s["cls"]
            top3 = sorted(c["probabilities"].items(), key=lambda kv: -kv[1])[:3]
            cline = ", ".join(f"{k} {v:.2f}" for k, v in top3) + f" (calibrated; P(scam)={c['p_scam']:.2f})"
            try:
                run.budget.use("compose_llm")
                res: LLMResult = self.llm.complete(COMPOSE_SYSTEM, compose_user(s["text"], cline, evidence, len(s["removed"])), max_tokens=6000)
                run.llm_calls.append(res)
                ans = C.parse_llm_answer(res.text)
                out["llm_answer"] = ans
            except (LLMError, C.ComposeError, BudgetExceeded) as e:
                out["escalate_reason"] = f"LLM step failed: {type(e).__name__}: {e}"
                out["flags"] = ["llm_failed"]
        return out

    def _evidence_text(self, s: AgentState, relevant: bool) -> str:
        lines = []
        for g in s.get("graph_items", []):
            lines.append(f"[{g['id']}] Graph: {g['detail']} ({', '.join(g['cases'][:5])}).")
        if relevant:
            for r in s.get("guidance", []):
                lines.append(f"[{r['id']}] {r['citation']}: {r['excerpt']}")
        return "\n".join(lines) or "(no evidence retrieved)"

    def _verify(self, s: AgentState) -> dict:
        relevant = self.conf.guidance_is_relevant(s.get("guidance_top"))
        sources = {g["id"]: f"{g['detail']} {' '.join(g['cases'])}" for g in s.get("graph_items", [])}
        if relevant:
            sources.update({r["id"]: r["excerpt"] for r in s.get("guidance", [])})
        ans = s.get("llm_answer")
        if s.get("escalate_reason") and "llm_failed" in s.get("flags", []):
            return {"route": "escalate"}
        if ans is None:
            problems = verify_claims(s["claims"], sources)       # deterministic composer: should be empty
            return {"route": "escalate" if problems else "ok", "claim_stats": claim_support_stats(s["claims"], sources),
                    "escalate_reason": "; ".join(problems) if problems else None}
        cited = ans["claims"] + [x for x in ans["next_steps"] if x["sources"]]
        stats = claim_support_stats(cited, sources)
        problems = verify_claims(cited, sources)
        problems += C.uncited_factlike_steps(ans["next_steps"])
        if problems:
            return {"route": "escalate", "escalate_reason": "unsupported claims: " + "; ".join(problems[:3]),
                    "flags": ["unsupported_claims"], "claim_stats": stats}
        if ans["verdict"] == "uncertain":
            return {"route": "escalate", "escalate_reason": "the model could not decide from the evidence", "flags": ["llm_uncertain"], "claim_stats": stats}
        if ans["verdict"] != s["verdict"]:
            return {"route": "escalate", "escalate_reason": f"conflicting evidence: model says {ans['verdict']}, learned score says {s['verdict']}",
                    "flags": ["conflict_llm_vs_score"], "claim_stats": stats}
        return {"route": "ok", "claims": ans["claims"], "next_steps": ans["next_steps"], "claim_stats": stats,
                "scam_type": ans["scam_type"] if ans["verdict"] == "scam" and ans["scam_type"] else s.get("scam_type")}

    def _escalate(self, s: AgentState) -> dict:
        reason = s.get("escalate_reason") or "needs human review"
        s["run"].escalate(reason)
        return {"route": "escalated", "escalate_reason": reason}

    def _finalize(self, s: AgentState) -> dict:
        return {}

    # ------------------------------------------------------------------ #
    # graph
    # ------------------------------------------------------------------ #
    def _build(self):
        g = StateGraph(AgentState)
        for name, fn in [("prepare", self._prepare), ("classify", self._classify), ("graph_lookup", self._graph_lookup),
                         ("search", self._search), ("assess", self._assess), ("rewrite", self._rewrite),
                         ("compose", self._compose), ("verify", self._verify), ("escalate", self._escalate),
                         ("finalize", self._finalize)]:
            g.add_node(name, fn)
        g.set_entry_point("prepare")
        g.add_edge("prepare", "classify")
        g.add_edge("classify", "graph_lookup")
        g.add_edge("graph_lookup", "search")
        g.add_edge("search", "assess")
        g.add_conditional_edges("assess", lambda s: s["route"], {"accept": "compose", "retry": "rewrite", "escalate": "escalate"})
        g.add_edge("rewrite", "search")
        g.add_edge("compose", "verify")
        g.add_conditional_edges("verify", lambda s: s["route"], {"ok": "finalize", "escalate": "escalate"})
        g.add_edge("escalate", "finalize")
        g.add_edge("finalize", END)
        return g.compile()

    # ------------------------------------------------------------------ #
    # public
    # ------------------------------------------------------------------ #
    def investigate(self, message: str) -> dict:
        t0 = time.perf_counter()
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        if len(message) > MAX_MESSAGE_CHARS:
            raise ValueError(f"message is longer than {MAX_MESSAGE_CHARS} characters")
        budget = ToolBudget(self.config.max_tool_calls, self.config.max_retries)
        run = Toolbox(self.graph, self.index, self.classifier, tuple(self.config.link_types or self.conf.link_types), budget,
                      llm=self.llm if self.config.use_llm else None, k=self.config.k, search_method=self.config.search_method)
        try:
            state = self._app.invoke({"message": message, "run": run, "flags": []})
        except BudgetExceeded as e:
            state = {"message": message, "entities": extract_entities(message), "cls": {"p_scam": 0.5, "probabilities": {}},
                     "route": "escalated", "escalate_reason": f"tool budget exceeded: {e}", "flags": ["budget_exceeded"],
                     "p_scam": 0.5, "confidence": 0.5, "removed": [], "graph_items": [], "linked": [], "guidance": []}
            run.escalate(state["escalate_reason"])
        result = self._result(state, run, time.perf_counter() - t0)
        self._audit(message, state, run, result)
        return result

    def _result(self, s: dict, run: Toolbox, elapsed: float) -> dict:
        escalated = s.get("route") == "escalated"
        tentative = "scam" if s.get("p_scam", 0.5) >= 0.5 else "legitimate"
        if escalated and tentative == "scam" and not s.get("scam_type") and s.get("cls", {}).get("top_scam_type"):
            s = {**s, "scam_type": self._top_type(s)}
        verdict = "uncertain" if escalated else s["verdict"]
        relevant = self.conf.guidance_is_relevant(s.get("guidance_top"))
        evidence = []
        cls = s.get("cls", {})
        if cls.get("probabilities"):
            evidence.append({"source": "classifier", "detail": f"wording resembles '{cls['label']}' (calibrated probability {cls['confidence']:.2f}; P(scam)={cls['p_scam']:.2f})"})
        for g in s.get("graph_items", []):
            evidence.append({"source": "graph", "id": g["id"], "detail": g["detail"], "cases": g["cases"]})
        claims = s.get("claims", [])
        for r in s.get("guidance", []):
            if relevant and any(r["id"] in c["sources"] for c in claims):
                evidence.append({"source": "guidance", "id": r["id"], "detail": r["excerpt"], "citation": r["citation"], "url": r["url"]})
        if s.get("removed"):
            evidence.append({"source": "message_check", "detail": f"{len(s['removed'])} sentence(s) addressed to an AI system were ignored"})
        if cls.get("probabilities") and not relevant and self.config.use_rag:
            evidence.append({"source": "note", "detail": "no relevant official guidance was found for this message"})
        usage = {"llm_calls": len(run.llm_calls), "input_tokens": sum(r.input_tokens for r in run.llm_calls),
                 "output_tokens": sum(r.output_tokens for r in run.llm_calls),
                 "cost_usd": sum((r.cost_usd or 0.0) for r in run.llm_calls)}
        return {
            "verdict": verdict,
            "tentative_verdict": tentative if escalated else None,
            "scam_type": None if verdict == "legitimate" else s.get("scam_type"),
            "confidence": round(s.get("confidence", 0.5), 4),
            "p_scam": round(s.get("p_scam", 0.5), 4),
            "entities": s["entities"].to_dict() if s.get("entities") else {},
            "linked_cases": [l["case_id"] for l in s.get("linked", [])],
            "evidence": evidence,
            "next_steps": [{"text": x["text"], "sources": x["sources"]} for x in (s.get("next_steps") or [{"text": t, "sources": []} for t in C.POLICY_STEPS["uncertain"]])],
            "needs_human_review": escalated,
            "review_reason": s.get("escalate_reason") if escalated else None,
            "flags": sorted(set(s.get("flags", []))),
            "claim_stats": s.get("claim_stats", {"total": 0, "supported": 0}),
            "retries": run.budget.retries,
            "tool_calls": run.budget.calls,
            "usage": usage,
            "latency_ms": round(elapsed * 1000, 1),
            "system": self.config.name,
        }

    def _audit(self, message: str, s: dict, run: Toolbox, result: dict) -> None:
        self.audit.write({
            "message": message_fingerprint(message),
            "entities_masked": mask_entities_dict(s["entities"]) if s.get("entities") else {},
            "verdict": result["verdict"], "scam_type": result["scam_type"], "confidence": result["confidence"],
            "needs_human_review": result["needs_human_review"], "review_reason": result["review_reason"],
            "flags": result["flags"], "linked_cases": result["linked_cases"],
            "tools": run.trace, "retries": result["retries"], "latency_ms": result["latency_ms"],
            "injection_removed": [f["pattern"] for f in s.get("removed", [])],
            "system": self.config.name,
        })
