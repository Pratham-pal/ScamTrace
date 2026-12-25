"""FastAPI service.   uvicorn src.api.main:app --reload

    POST /investigate  {"message": "..."}   ->  verdict, evidence, next steps, needs_human_review, ...
    GET  /health

The message is not stored: the audit log (logs/audit.jsonl) holds a hash, the length and masked
entities only. If an LLM is configured (ANTHROPIC_API_KEY), the message text (with injection-like
sentences removed) is sent to the Claude API; /health reports whether that is the case.
"""
from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.agent import MAX_MESSAGE_CHARS, ScamTraceAgent


class InvestigateRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)


def create_app(agent_factory: Callable[[], ScamTraceAgent] | None = None) -> FastAPI:
    if agent_factory is None:
        from src.agent.factory import load_agent
        agent_factory = load_agent

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.agent = agent_factory()
        app.state.lock = threading.Lock()      # one investigation at a time: the models are shared
        yield

    app = FastAPI(title="ScamTrace", version="1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        agent = app.state.agent
        return {"status": "ok", "llm": getattr(agent.llm, "model", None) if agent.config.use_llm else None,
                "graph": agent.graph.stats() if agent.graph else None, "system": agent.config.name}

    @app.post("/investigate")
    def investigate(req: InvestigateRequest):
        if not req.message.strip():
            raise HTTPException(status_code=422, detail="message must not be blank")
        with app.state.lock:
            return app.state.agent.investigate(req.message)

    return app


app = create_app()
