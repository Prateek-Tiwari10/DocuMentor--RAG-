"""Phase 8: answer-level metrics on golden set v2. Pure functions, no network.

Every context block is placed on the same ruler as the gold quotes (character offsets in the normalized
page), so "did the model get the evidence" and "did it cite the evidence" use the retriever eval's rules.
"""
import builtins
import math
import re
import statistics
import sys

from documentor.evaluation import is_hit
from documentor.evaluation.metrics import cited_blocks, unit_coverage
from documentor.evaluation.span_metrics import GoldQuestion, Range, facet_covered, is_relevant
from documentor.evaluation.units import block_range
from documentor.generation.citations import normalize_fences, split_fences

OUTCOMES = ("complete", "partial", "generator_miss", "retrieval_miss")

IMPORT = re.compile(r"^\s*import\s+([^\n#]+)", re.M)
FROM_IMPORT = re.compile(r"^\s*from\s+([\w.]+)\s+import\s+(\([^)]*\)|[^\n#]+)", re.M)
CAMEL = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+\b")
DEFINED = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", re.M)
ASSIGNED = re.compile(r"^[ \t]*([A-Za-z_][\w \t,]*?)[ \t]*(?::[^=\n]+)?=(?!=)", re.M)
COMMENT = re.compile(r"#[^\n]*")
STDLIB = set(sys.stdlib_module_names)
BUILTINS = set(dir(builtins))


def block_ranges(blocks: list[dict], ranges: dict[str, Range | None]) -> list[Range | None]:
    """Each block's range; a truncated block keeps only its surviving text (the chunking eval's rule)."""
    return [block_range(b, ranges) for b in blocks]


def code_of(text: str) -> str:
    return "\n".join(seg for seg, is_code in split_fences(normalize_fences(text)) if is_code)


def _split_names(clause: str) -> list[str]:
    """`A, B as C` or `(A,\n B)` -> ["A", "B"]."""
    clause = clause.strip().strip("()")
    return [part.split(" as ")[0].strip() for part in clause.replace("\n", " ").split(",") if part.strip()]


def api_names(code: str) -> set[str]:
    """Module paths and names the code imports, plus CamelCase names, minus the standard library,
    builtins and names the code defines itself."""
    code = COMMENT.sub("", code)
    names: set[str] = set()
    stdlib_names: set[str] = set()
    for clause in IMPORT.findall(code):
        for path in _split_names(clause):
            (stdlib_names if path.split(".")[0] in STDLIB else names).add(path)
    for module, clause in FROM_IMPORT.findall(code):
        imported = _split_names(clause)
        if module.split(".")[0] in STDLIB or module.startswith("."):
            stdlib_names |= set(imported) | {module}
        else:
            names |= {module, *imported}
    names |= set(CAMEL.findall(code))
    defined = set(DEFINED.findall(code))
    for target in ASSIGNED.findall(code):
        defined |= {t.strip() for t in target.split(",") if t.strip().isidentifier()}
    return {n for n in names if n not in stdlib_names | defined | BUILTINS and n != "*"}


def ungrounded_names(answer_text: str, context_text: str) -> list[str]:
    """API names in the answer's code that appear nowhere in the context, as a whole word."""
    return sorted(n for n in api_names(code_of(answer_text))
                  if not re.search(rf"(?<!\w){re.escape(n)}(?!\w)", context_text))


def outcome(facets: int, in_context: int, cited: int) -> str:
    if facets and cited == facets:
        return "complete"
    if cited:
        return "partial"
    return "generator_miss" if in_context else "retrieval_miss"


def score_answer(a: dict, item: dict, gold: GoldQuestion, ranges: dict, ratio: float) -> dict:
    """Code-checked scores for one in-scope answer. A refusal cites nothing."""
    refused = a["refused"]
    ctx = [u for u in block_ranges(a["blocks"], ranges) if u]
    cited = [] if refused else cited_blocks(a)
    cited_ranges = block_ranges(cited, ranges)
    cited_units = [u for u in cited_ranges if u]
    in_ctx = [facet_covered(ctx, alts, ratio) for alts in gold.facets]
    in_cited = [facet_covered(cited_units, alts, ratio) for alts in gold.facets]
    relevant = [bool(u) and is_relevant(u, gold.spans(), ratio) for u in cited_ranges]
    covered, total = (0, 0) if refused else unit_coverage(a["text"])
    usage = a.get("usage") or {}
    n_ctx, n_cited = sum(in_ctx), sum(in_cited)
    ungrounded = [] if refused else ungrounded_names(a["text"], "\n".join(b.get("text") or "" for b in a["blocks"]))
    return {"refused": refused, "facets": len(gold.facets),
            "facets_in_context": n_ctx, "facets_cited": n_cited,
            "context_recall": n_ctx / len(gold.facets), "cited_recall": n_cited / len(gold.facets),
            "cited": [b["n"] for b in cited], "cited_relevant": sum(relevant),
            "citation_precision": sum(relevant) / len(cited) if cited else None,
            "seen_not_cited": [i + 1 for i, (c, s) in enumerate(zip(in_ctx, in_cited)) if c and not s],
            "outcome": outcome(len(gold.facets), n_ctx, n_cited),
            "refusal_cause": ("generator" if n_ctx else "retrieval") if refused else None,
            "invalid_citations": len(a["invalid_citations"]),
            "cited_expected_section": any(is_hit(b, item) for b in cited),
            "section_in_context": any(is_hit(b, item) for b in a["blocks"]),
            "has_code": bool(code_of(a["text"])) and not refused,
            "ungrounded": ungrounded,
            "unit_covered": covered, "unit_total": total,
            "unlocated_blocks": sum(u is None for u in block_ranges(a["blocks"], ranges)),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": usage.get("reasoning_tokens")}


def pct(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile, the rule eval_answers.py uses for p50 generate ms."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def summarize(rows: dict[str, dict], ids: list[str], latencies: dict[str, int | None]) -> dict:
    """Recall-style shares are means over questions; citation shares are over answered questions."""
    sel = [rows[q] for q in ids]
    answered = [r for r in sel if not r["refused"]]
    n, m = len(sel), len(answered)
    mean = lambda xs: statistics.mean(xs) if xs else None
    with_cites = [r["citation_precision"] for r in answered if r["citation_precision"] is not None]
    with_code = [r for r in answered if r["has_code"]]
    units = sum(r["unit_total"] for r in answered)
    tok = lambda key: mean([r[key] for r in sel if r[key] is not None])
    gen_ms = [latencies[q] for q in ids if latencies.get(q) is not None]
    totals = [r["prompt_tokens"] + r["completion_tokens"] for r in sel if r["prompt_tokens"] is not None]
    return {"questions": n, "answered": m, "facets": sum(r["facets"] for r in sel),
            "context_recall": mean([r["context_recall"] for r in sel]),
            "cited_recall": mean([r["cited_recall"] for r in sel]),
            "citation_precision": mean(with_cites),
            "citation_validity": sum(r["invalid_citations"] == 0 for r in answered) / m if m else None,
            "section_coverage": sum(r["cited_expected_section"] for r in answered) / m if m else None,
            "answers_with_code": len(with_code),
            "ungrounded_rate": sum(bool(r["ungrounded"]) for r in answered) / m if m else None,
            "ungrounded_rate_code": sum(bool(r["ungrounded"]) for r in with_code) / len(with_code) if with_code else None,
            "unit_coverage": sum(r["unit_covered"] for r in answered) / units if units else None,
            "outcomes": {o: sum(r["outcome"] == o for r in sel) for o in OUTCOMES},
            "false_refusals": {q: rows[q]["refusal_cause"] for q in ids if rows[q]["refused"]},
            "prompt_tokens": tok("prompt_tokens"), "completion_tokens": tok("completion_tokens"),
            "reasoning_tokens": tok("reasoning_tokens"),
            "tokens_per_answer": round(mean(totals)) if totals else None,
            "p50_generate_ms": pct(gen_ms, 0.5), "p95_generate_ms": pct(gen_ms, 0.95)}
