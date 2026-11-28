"""Chunking-independent retrieval metrics over gold evidence spans.

Every unit of text (a gold quote, a recursive chunk, a parent, a fixed window) is placed on one shared
coordinate system: the page's text with every whitespace run collapsed to one space. A retrieved unit is
then just (page_slug, start, end), so units from different chunkers can be compared fairly.
"""
import random
import re
import statistics
from dataclasses import dataclass

WS = re.compile(r"\s+")

Range = tuple[str, int, int]  # (page_slug, start, end) in normalized page text


def norm(text: str) -> str:
    return WS.sub(" ", text).strip()


def locate(page_norm: str, text: str, cursor: int = 0) -> tuple[int, int] | None:
    """Find text in the normalized page, preferring the first match at or after `cursor`."""
    t = norm(text)
    if not t:
        return None
    i = page_norm.find(t, cursor)
    if i < 0:
        i = page_norm.find(t)
    return (i, i + len(t)) if i >= 0 else None


def locate_in_order(page_norm: str, texts: list[str]) -> list[tuple[int, int] | None]:
    """Locate a page's units in chunker order. Each unit starts after the previous unit's start,
    so repeated text (the same import block twice) maps to the right copy."""
    out, cursor = [], 0
    for text in texts:
        span = locate(page_norm, text, cursor)
        out.append(span)
        if span:
            cursor = span[0] + 1
    return out


def merge(ranges: list[Range]) -> list[Range]:
    out: list[Range] = []
    for slug, s, e in sorted(ranges):
        if out and out[-1][0] == slug and s <= out[-1][2]:
            out[-1] = (slug, out[-1][1], max(out[-1][2], e))
        else:
            out.append((slug, s, e))
    return out


def total(ranges: list[Range]) -> int:
    return sum(e - s for _, s, e in merge(ranges))


def overlap(a: Range, b: Range) -> int:
    if a[0] != b[0]:
        return 0
    return max(0, min(a[2], b[2]) - max(a[1], b[1]))


def intersection(a: list[Range], b: list[Range]) -> int:
    a, b = merge(a), merge(b)
    return sum(overlap(x, y) for x in a for y in b)


@dataclass
class GoldQuestion:
    qid: str
    facets: list[list[Range]]  # each facet: alternative spans, any one of which satisfies it

    def spans(self) -> list[Range]:
        return [s for alts in self.facets for s in alts]


def is_relevant(unit: Range, spans: list[Range], ratio: float) -> bool:
    """A unit is relevant if it overlaps some gold span by at least `ratio` of the smaller of the two.
    A short span must be mostly inside the unit; a long span only needs to fill most of a small unit."""
    unit_len = unit[2] - unit[1]
    return any(overlap(unit, s) >= ratio * min(unit_len, s[2] - s[1]) for s in spans if overlap(unit, s) > 0)


def coverage(units: list[Range], span: Range) -> float:
    return intersection(units, [span]) / (span[2] - span[1])


def facet_covered(units: list[Range], alternatives: list[Range], ratio: float) -> bool:
    return any(coverage(units, alt) >= ratio for alt in alternatives)


def best_alternatives(units: list[Range], q: GoldQuestion) -> list[Range]:
    """For the token-level metrics, each facet contributes the alternative the retriever covered best."""
    return [max(alts, key=lambda a: (coverage(units, a), -alts.index(a))) for alts in q.facets]


def question_metrics(units: list[Range | None], q: GoldQuestion, k: int, ratio: float = 0.5) -> dict:
    """Metrics for one question at cut-off k. `units` are the ranked results' ranges (None = not located)."""
    top = units[:k]
    found = [u for u in top if u]
    rel = [bool(u) and is_relevant(u, q.spans(), ratio) for u in top]
    covered = [facet_covered(found, alts, ratio) for alts in q.facets]
    gold = best_alternatives(found, q)
    inter = intersection(found, gold)
    retrieved, gold_len = total(found), total(gold)
    first = next((i + 1 for i, r in enumerate(rel) if r), None)
    return {
        "hit": any(rel),
        "recall": sum(covered) / len(q.facets),
        "all_facets": all(covered),
        "precision": sum(rel) / len(top) if top else 0.0,
        "relevant": sum(rel),
        "returned": len(top),
        "rr": 1 / first if first else 0.0,
        "first_rank": first,
        "span_recall": inter / gold_len if gold_len else 0.0,
        "span_precision": inter / retrieved if retrieved else 0.0,
        "span_iou": inter / (retrieved + gold_len - inter) if retrieved + gold_len - inter else 0.0,
        "covered_facets": [i for i, c in enumerate(covered) if c],
    }


def summarize(rows: list[dict]) -> dict:
    keys = ["hit", "recall", "all_facets", "precision", "rr", "span_recall", "span_precision", "span_iou", "returned"]
    return {key: statistics.mean(float(r[key]) for r in rows) for key in keys}


def paired_bootstrap(a: list[float], b: list[float], n: int = 10000, seed: int = 0) -> dict:
    """Mean of (b - a) over questions, with a 95% percentile interval from resampling questions."""
    rng = random.Random(seed)
    diffs = [y - x for x, y in zip(a, b)]
    size = len(diffs)
    means = sorted(statistics.mean(rng.choice(diffs) for _ in range(size)) for _ in range(n))
    lo, hi = means[int(0.025 * n)], means[int(0.975 * n) - 1]
    return {"diff": statistics.mean(diffs), "lo": lo, "hi": hi, "clear": lo > 0 or hi < 0}
