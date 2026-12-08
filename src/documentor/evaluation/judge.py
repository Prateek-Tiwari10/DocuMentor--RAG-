"""Generator judge: RAGAS faithfulness and answer relevancy plus an ALCE-style citation check, all scored by
one OpenAI judge model, and the reliability check against reference grades.

Every judge call is cached, and a spend ledger stops the run before the phase's cost cap is passed.
"""
import asyncio
import contextvars
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from documentor.evaluation.ragas_eval import Sample, cache_key, cache_read, cache_write
from documentor.generation.prompt import format_block

METRICS = ("faithfulness", "answer_relevancy", "citation_support")
THRESHOLDS = {"faithfulness": 0.8, "answer_relevancy": 0.7, "citation_support": 0.8}  # fixed by the Phase 9 spec
REFERENCE_FIELD = {"faithfulness": "supported", "answer_relevancy": "relevant", "citation_support": "citations_ok"}
TRUST_AGREEMENT, TRUST_KAPPA = 0.80, 0.60
CITATION_VERSION = "citation-support-v1"

CITATION_PROMPT = """You check citations in an answer about LangGraph documentation.
Split the answer into statements: each prose sentence or list item is one statement, and each code block is one statement together with the citation on the line after it.
For each statement, decide:
- needs_citation: true if it states a fact, an API, a parameter or code taken from the documentation. False for greetings, transitions, restating the question, general programming knowledge that is not about LangGraph, and statements that the documentation does not cover something.
- cited: the [n] numbers attached to it.
- supported: true if the cited blocks together contain what the statement says. For code: true if it uses the same APIs, imports and parameters as the cited blocks, even when variable names, values or the order of lines differ.
Return JSON only: {{"statements": [{{"text": "...", "needs_citation": true, "cited": [1], "supported": true}}]}}

Context blocks:
{context}

Answer:
{answer}"""


# ---------------------------------------------------------------- pure helpers

def context_blocks(answer: dict) -> list[str]:
    """The numbered blocks exactly as the answer model saw them (a truncated block keeps its truncated text)."""
    return [format_block(b["n"], b, b.get("text") or "") for b in answer["blocks"]]


def context_text(answer: dict) -> str:
    return "\n\n".join(context_blocks(answer))  # build_context joins the blocks the same way


def judgeable_ids(answers: dict, in_scope: list[str]) -> list[str]:
    """Answered in-scope questions only: refusals and out-of-scope questions never reach the judge."""
    return [q for q in in_scope if q in answers and not answers[q]["refused"]]


def parse_statements(text: str | None) -> list[dict] | None:
    """The citation judge's statement list, or None when the reply isn't the JSON shape asked for."""
    if not text:
        return None
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):]
    try:
        data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    except (ValueError, TypeError):
        return None
    statements = data.get("statements") if isinstance(data, dict) else None
    if not isinstance(statements, list) or not all(isinstance(s, dict) for s in statements):
        return None
    return statements


def citation_support(statements: list[dict] | None) -> float | None:
    """Statements that need a citation and are cited and supported, over statements that need a citation."""
    if statements is None:
        return None
    need = [s for s in statements if s.get("needs_citation") is True]
    if not need:
        return None
    return sum(bool(s.get("cited")) and s.get("supported") is True for s in need) / len(need)


def label(metric: str, score: float | None) -> str | None:
    return None if score is None else ("Y" if score >= THRESHOLDS[metric] else "N")


def cohen_kappa(reference: list[str], judge: list[str]) -> float | None:
    """Kappa for Y/N labels; None (undefined) when every reference grade is the same."""
    n = len(reference)
    if n == 0 or len(set(reference)) == 1:
        return None
    observed = sum(r == j for r, j in zip(reference, judge)) / n
    expected = sum(reference.count(x) * judge.count(x) for x in ("Y", "N")) / (n * n)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def reliability(reference: dict[str, dict], scores: dict[str, dict]) -> dict:
    """Agreement and kappa per metric between the judge (thresholded) and the reference grades."""
    out = {}
    for metric in METRICS:
        pairs = [(row[REFERENCE_FIELD[metric]], label(metric, scores.get(q, {}).get(metric)))
                 for q, row in reference.items()]
        pairs = [(r, j) for r, j in pairs if j is not None]
        ref, jud = [p[0] for p in pairs], [p[1] for p in pairs]
        agree = sum(r == j for r, j in pairs) / len(pairs) if pairs else None
        kappa = cohen_kappa(ref, jud)
        if agree is None:
            trusted, note = False, "no scored answers"
        elif kappa is None:
            trusted = agree >= TRUST_AGREEMENT
            note = "kappa undefined: every reference grade is the same, so agreement only"
        else:
            trusted, note = agree >= TRUST_AGREEMENT and kappa >= TRUST_KAPPA, ""
        table = {r: {j: sum(a == r and b == j for a, b in pairs) for j in ("Y", "N")} for r in ("Y", "N")}
        out[metric] = {"n": len(pairs), "agreement": agree, "kappa": kappa, "trusted": trusted,
                       "status": "trusted" if trusted else "uncalibrated", "note": note, "table": table,
                       "disagreements": [q for q in reference if q in scores
                                         and label(metric, scores[q].get(metric)) not in (None, reference[q][REFERENCE_FIELD[metric]])]}
    return out


# ---------------------------------------------------------------- cost

class CostStop(RuntimeError):
    pass


@dataclass
class CostLedger:
    """All fresh judge spend for the phase, kept on disk so the cap covers every run."""
    path: Path
    cap_usd: float
    data: dict = field(default_factory=dict)

    def __post_init__(self):
        self.path = Path(self.path)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"total_usd": 0.0, "by_model": {}}

    @property
    def spent(self) -> float:
        return self.data["total_usd"]

    def add(self, model: str, prompt_tokens: int, completion_tokens: int, prices: dict) -> float:
        cost = prompt_tokens * prices["input"] / 1e6 + completion_tokens * prices["output"] / 1e6
        m = self.data["by_model"].setdefault(model, {"usd": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "calls": 0})
        m["usd"] += cost
        m["prompt_tokens"] += prompt_tokens
        m["completion_tokens"] += completion_tokens
        m["calls"] += 1
        self.data["total_usd"] += cost
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))
        return cost

    def check(self, projected_more: float) -> None:
        if self.spent + projected_more > self.cap_usd:
            raise CostStop(f"Stopping: ${self.spent:.4f} spent plus ${projected_more:.4f} projected would pass the "
                           f"${self.cap_usd:.2f} cap.")


# ---------------------------------------------------------------- the judge

CALLS: contextvars.ContextVar[list | None] = contextvars.ContextVar("judge_calls", default=None)


class Judge:
    """RAGAS faithfulness and answer relevancy plus the citation check, with one OpenAI model.

    Calls are recorded per scoring task through a context variable, so concurrent answers keep their own
    token counts, finish reasons and raw outputs (used for the pilot checks)."""

    def __init__(self, cfg: dict, model: str, prices: dict, ledger: CostLedger, embedder=None, client=None):
        import httpx
        import ragas
        from dotenv import load_dotenv
        from openai import AsyncOpenAI
        from ragas.embeddings.base import BaseRagasEmbedding
        from ragas.llms import llm_factory
        from ragas.metrics import collections

        from documentor.config import resolve
        from documentor.retrieval.dense import get_embedder

        ev = cfg["evaluation"]
        os.environ["RAGAS_DO_NOT_TRACK"] = "true"
        self.model, self.prices, self.ledger = model, prices, ledger
        self.version = ragas.__version__
        self.max_tokens = ev["judge_max_tokens"]
        self.citation_max_tokens = ev["judge_citation_max_tokens"]
        self.cache_root = resolve(ev["ragas_cache_path"])
        self.citation_cache = resolve(ev["judge_cache_path"])

        async def on_response(response):
            await response.aread()
            calls = CALLS.get()
            if calls is None or response.status_code != 200:
                return
            body = response.json()
            usage = body.get("usage") or {}
            choice = (body.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = message.get("content") or json.dumps([t.get("function", {}).get("arguments")
                                                            for t in message.get("tool_calls") or []])
            calls.append({"prompt_tokens": usage.get("prompt_tokens", 0),
                          "completion_tokens": usage.get("completion_tokens", 0),
                          "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                          "finish_reason": choice.get("finish_reason"), "content": content})

        if client is None:
            load_dotenv(resolve(".env"))
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env (see .env.example).")
            client = AsyncOpenAI(api_key=key, base_url=ev.get("judge_base_url"), max_retries=ev["judge_max_retries"],
                                 http_client=httpx.AsyncClient(timeout=120, event_hooks={"response": [on_response]}))
        self.client = client
        bge = embedder or get_embedder(cfg["embedding"]["model"])

        class BgeEmbeddings(BaseRagasEmbedding):
            def embed_text(self, text: str, **kwargs) -> list[float]:
                return bge.embed_query(text)

            async def aembed_text(self, text: str, **kwargs) -> list[float]:
                return bge.embed_query(text)

            def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
                return [bge.embed_query(t) for t in texts]

            async def aembed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
                return [bge.embed_query(t) for t in texts]

        embeddings = BgeEmbeddings()

        def build(limit: int) -> dict:
            # RAGAS maps max_tokens to max_completion_tokens and sends temperature=1.0 (the only value
            # gpt-6 models accept) for this model family.
            llm = llm_factory(model, client=client, max_tokens=limit)
            return {"faithfulness": collections.Faithfulness(llm=llm),
                    "answer_relevancy": collections.AnswerRelevancy(llm=llm, embeddings=embeddings)}

        self.metrics = {1: build(self.max_tokens), 2: build(self.max_tokens * 2)}

    # -- one call record set per scoring task

    def _spend(self, calls: list[dict]) -> dict:
        p = sum(c["prompt_tokens"] for c in calls)
        o = sum(c["completion_tokens"] for c in calls)
        cost = self.ledger.add(self.model, p, o, self.prices) if calls else 0.0
        return {"prompt_tokens": p, "completion_tokens": o, "usd": cost, "calls": len(calls),
                "length_cutoffs": sum(c["finish_reason"] == "length" for c in calls)}

    async def _ragas(self, sample: Sample, metric: str) -> dict:
        key = cache_key(sample, metric, self.model, self.version)
        entry = cache_read(self.cache_root, key)
        if entry is not None:
            return entry | {"cached": True}
        attempts = []
        for size in (1, 2):  # retry once with a larger output limit if a reply was cut off
            calls: list[dict] = []
            CALLS.set(calls)
            value, error = None, None
            try:
                kwargs = {"user_input": sample.question, "response": sample.answer}
                if metric == "faithfulness":
                    kwargs["retrieved_contexts"] = sample.contexts
                value = float((await self.metrics[size][metric].ascore(**kwargs)).value)
                if math.isnan(value):
                    value, error = None, "metric returned NaN"
            except Exception as e:  # noqa: BLE001 - stored with the score; transient errors are not cached
                error = f"{type(e).__name__}: {str(e)[:300]}"
            spend = self._spend(calls)
            attempts.append(spend | {"outputs": [c["content"] for c in calls]})
            if not spend["length_cutoffs"]:
                break
        last = attempts[-1]
        entry = {"value": value if not last["length_cutoffs"] else None,
                 "error": error if not last["length_cutoffs"] else "output cut off twice",
                 "usd": sum(a["usd"] for a in attempts), "attempts": attempts,
                 "created_at": datetime.now().isoformat(timespec="seconds")}
        if entry["error"] is None or "NaN" in entry["error"]:
            cache_write(self.cache_root, key, entry)
        return entry | {"cached": False}

    async def _citations(self, qid: str, answer_text: str, context: str) -> dict:
        prompt = CITATION_PROMPT.format(context=context, answer=answer_text)
        key = hashlib.sha256(json.dumps([qid, prompt, self.model, CITATION_VERSION]).encode()).hexdigest()
        entry = cache_read(self.citation_cache, key)
        if entry is not None:
            return entry | {"cached": True}
        attempts, statements, invalid = [], None, 0
        limit = self.citation_max_tokens
        for _ in range(3):  # at most: one retry for a cut-off reply, one for invalid JSON
            calls: list[dict] = []
            CALLS.set(calls)
            error = None
            try:
                await self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=limit, response_format={"type": "json_object"})
            except Exception as e:  # noqa: BLE001
                error = f"{type(e).__name__}: {str(e)[:300]}"
            spend = self._spend(calls)
            attempts.append(spend | {"error": error})
            if error:
                break
            if spend["length_cutoffs"]:
                if limit > self.citation_max_tokens:
                    break
                limit *= 2
                continue
            statements = parse_statements(calls[-1]["content"])
            if statements is not None:
                break
            invalid += 1
            if invalid == 2:
                break
        error = attempts[-1].get("error")
        entry = {"value": citation_support(statements), "statements": statements, "invalid_json": invalid,
                 "error": error or (None if statements is not None else "invalid JSON or cut off"),
                 "usd": sum(a["usd"] for a in attempts), "attempts": attempts,
                 "created_at": datetime.now().isoformat(timespec="seconds")}
        if not error:
            cache_write(self.citation_cache, key, entry)
        return entry | {"cached": False}

    async def score_answer(self, qid: str, question: str, answer: dict) -> dict:
        contexts = context_blocks(answer)
        sample = Sample(qid, question, answer["text"], contexts, "")
        faith, relevance, cites = await asyncio.gather(
            self._ragas(sample, "faithfulness"), self._ragas(sample, "answer_relevancy"),
            self._citations(qid, answer["text"], context_text(answer)))
        return {"faithfulness": faith, "answer_relevancy": relevance, "citation_support": cites}

    def run(self, items: list[tuple[str, str, dict]], concurrency: int, on_first: int = 3, report=print) -> dict:
        """Score (qid, question, answer) items. After `on_first` answers, project the spend and stop if the
        projection passes the cap; before each later answer, stop if one more would pass it."""
        loop = asyncio.new_event_loop()
        results: dict[str, dict] = {}

        async def one(item):
            qid, question, answer = item
            results[qid] = await self.score_answer(qid, question, answer)
            row = results[qid]
            cost = sum(e["usd"] for e in row.values() if not e["cached"])
            vals = " ".join(f"{m[:5]}={e['value']:.2f}" if e["value"] is not None else f"{m[:5]}=None"
                            for m, e in row.items())
            cached = all(e["cached"] for e in row.values())
            report(f"  {qid:<5} {vals}  ${cost:.4f}{'  (cache)' if cached else ''}")
            return cost, cached

        async def main():
            head, rest = items[:on_first], items[on_first:]
            costs = [c for c, cached in await asyncio.gather(*(one(i) for i in head)) if not cached]
            per = (sum(costs) / len(costs)) if costs else 0.0
            if costs:
                report(f"\nFirst {len(head)} answers: ${sum(costs):.4f} fresh, ${per:.4f} per answer; projected "
                       f"${self.ledger.spent + per * len(rest):.4f} phase total after this run "
                       f"(cap ${self.ledger.cap_usd:.2f}).\n")
            self.ledger.check(per * len(rest))
            sem = asyncio.Semaphore(concurrency)

            async def guarded(item):
                async with sem:
                    self.ledger.check(per)
                    await one(item)

            await asyncio.gather(*(guarded(i) for i in rest))

        try:
            loop.run_until_complete(main())
        finally:
            loop.close()
        return results
