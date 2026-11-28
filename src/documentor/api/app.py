"""HTTP API for the live demo: POST /api/ask answers one question, GET /api/health reports readiness.

The process holds one copy of the embedding model, so questions run one at a time behind a lock.
Models and indexes load in a background thread, so the server answers /api/health while it warms up.
Run locally with: uvicorn documentor.api.app:app --port 8000
"""
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Callable, Literal

import groq
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from documentor.api.guard import MESSAGES, Guard
from documentor.config import load_config, resolve
from documentor.generation.llm import GenerationError
from documentor.language import detect_language

VERSION = os.environ.get("GIT_SHA", "dev")
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}
LANGUAGE_NAMES = {"python": "Python", "js": "JavaScript"}


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    language: Literal["auto", "python", "js"] = "auto"


class Source(BaseModel):
    n: int
    heading_path: str
    url: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[Source]
    language: str
    language_reason: str
    cache_hit: bool
    timings: dict[str, int]
    questions_left_today: int
    version: str


def configure(cfg: dict) -> dict:
    """Settings for serving rather than evaluating: fail fast when Groq says to wait a long time."""
    cfg["llm"]["max_retry_wait_s"] = float(os.environ.get("DOCUMENTOR_MAX_RETRY_WAIT_S", 20))
    return cfg


def warm_up(cfg: dict) -> dict:
    """Load everything a question needs, so the first visitor doesn't wait for it. Returns chunk counts."""
    from documentor.generation.llm import get_encoding
    from documentor.language import load_vocab
    from documentor.retrieval.dense import get_embedder, get_store
    from documentor.retrieval.hybrid import get_index

    model, strategy = cfg["embedding"]["model"], cfg["retrieval"]["strategy"]
    get_embedder(model).embed_query("warm up")
    store = get_store(strategy, model)
    counts = {lang: store.count(lang) for lang in cfg["corpus"]["languages"]}
    for lang in cfg["corpus"]["languages"]:
        get_index(strategy, model, lang)
    load_vocab()
    get_encoding(cfg["generation"]["budget_encoding"])
    return counts


def default_answer(question: str, language: str):
    from documentor.pipeline import answer
    return answer(question, language=language)


class State:
    def __init__(self, guard: Guard):
        self.guard = guard
        self.ready = False
        self.error: str | None = None
        self.chunks: dict[str, int] = {}
        self.lock = threading.Lock()


def client_ip(request: Request) -> str:
    """nginx and the web page pass the visitor's address in X-Client-IP; trust it only from this machine."""
    host = request.client.host if request.client else ""
    if host in LOCAL_HOSTS:
        return request.headers.get("x-client-ip") or host
    return host


def log_event(**fields) -> None:
    print(json.dumps({"event": "ask", **fields}), flush=True)


def create_app(answer_fn: Callable | None = None, warm: Callable | None = warm_up, guard: Guard | None = None,
               has_key: bool | None = None, lock_timeout_s: float = 90) -> FastAPI:
    cfg = configure(load_config())
    load_dotenv(resolve(".env"))
    state = State(guard or Guard.from_env())
    key_present = bool(os.environ.get("GROQ_API_KEY")) if has_key is None else has_key
    answer_fn = answer_fn or default_answer

    def load() -> None:
        try:
            state.chunks = warm(cfg) if warm else {}
            state.ready = True
        except Exception as e:  # surfaced on /api/health instead of crashing the container
            state.error = f"{type(e).__name__}: {e}"
            print(f"warm-up failed: {state.error}", flush=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        threading.Thread(target=load, daemon=True).start()
        yield

    app = FastAPI(title="DocuMentor API", version=VERSION, lifespan=lifespan, docs_url="/api/docs",
                  openapi_url="/api/openapi.json", redoc_url=None,
                  description="Answers LangGraph questions from the official docs, with checked citations.")
    app.state.documentor = state

    @app.get("/api/health")
    def health() -> dict:
        r = cfg["retrieval"]
        return {"status": "ok" if state.ready else "error" if state.error else "starting",
                "version": VERSION, "error": state.error, "groq_key": key_present, "chunks": state.chunks,
                "questions_left_today": state.guard.remaining(), "answer_model": cfg["llm"]["model"],
                "embedding_model": cfg["embedding"]["model"],
                "retrieval": f"{r['strategy']} · {r['mode']}" + (" · rerank" if r["rerank"] else "")}

    @app.post("/api/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request) -> AskResponse:
        if state.error:
            raise HTTPException(503, "The demo failed to start. The owner has been told; please try later.")
        if not state.ready:
            raise HTTPException(503, "The demo is still loading its search model. Please try again in a minute.")
        if not key_present:
            raise HTTPException(503, "The demo isn't fully set up yet (no model API key).")
        refusal = state.guard.check(client_ip(request))
        if refusal:
            raise HTTPException(429, MESSAGES[refusal])
        if not state.lock.acquire(timeout=lock_timeout_s):
            raise HTTPException(503, "The demo is busy with other questions. Please try again in a minute.")
        start = time.perf_counter()
        try:
            if body.language == "auto":
                language, reason = detect_language(body.question)
            else:
                language, reason = body.language, "chosen"
            a = answer_fn(body.question, language)
        except groq.RateLimitError:
            raise HTTPException(503, "The model provider's free-tier limit was reached. Please try again later.")
        except (groq.APIConnectionError, groq.APITimeoutError, groq.InternalServerError):
            raise HTTPException(503, "The model provider didn't respond. Please try again in a minute.")
        except GenerationError:
            raise HTTPException(502, "The model ran out of room before answering. Try a narrower question.")
        finally:
            state.lock.release()
        if not a.cache_hit and a.usage:
            state.guard.record_model_call()
        log_event(language=language, refused=a.refused, cache_hit=a.cache_hit, sources=len(a.sources),
                  total_ms=int((time.perf_counter() - start) * 1000), version=VERSION)
        return AskResponse(
            answer=a.text, refused=a.refused,
            sources=[Source(n=s["n"], heading_path=s["heading_path"], url=s["url"]) for s in a.sources],
            language=language, language_reason=reason, cache_hit=a.cache_hit,
            timings={k: int(v) for k, v in a.timings.items()},
            questions_left_today=state.guard.remaining(), version=VERSION)

    return app


app = create_app()
