"""Where every returnable unit (chunk, parent, fixed window) sits in its normalized page."""
import statistics
from collections import defaultdict

from documentor.evaluation.span_metrics import Range, locate_in_order, norm
from documentor.ingest.chunker import PARENT_STRATEGIES, chunk_pages


def unit_key(strategy: str) -> str:
    """The field search() results carry for a unit: parent_id for parents, id for chunks."""
    return "parent_id" if strategy in PARENT_STRATEGIES else "id"


def percentile(values: list[int], q: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))] if ordered else 0


def unit_ranges(strategy: str, cfg: dict, pages: list[dict]) -> tuple[dict[str, Range | None], dict]:
    """Map every returnable unit id to its (slug, start, end) in the normalized page, plus stats."""
    slugs = [p["slug"] for p in pages]
    if len(set(slugs)) != len(slugs):
        raise ValueError("unit_ranges needs one language view per page")
    chunks, parents = chunk_pages(pages, strategy, cfg)
    units = parents if strategy in PARENT_STRATEGIES else chunks
    key = unit_key(strategy)
    by_page: dict[str, list[dict]] = defaultdict(list)
    for unit in units:  # chunker order within each page
        by_page[unit["page_slug"]].append(unit)
    page_norm = {p["slug"]: norm(p["text"]) for p in pages}
    ranges: dict[str, Range | None] = {}
    for slug, page_units in by_page.items():
        for unit, span in zip(page_units, locate_in_order(page_norm[slug], [u["text"] for u in page_units])):
            ranges[unit[key]] = (slug, *span) if span else None
    unlocated = [uid for uid, r in ranges.items() if r is None]
    tokens = [u["tokens"] for u in units]
    stats = {"strategy": strategy, "units": len(units), "located": len(ranges) - len(unlocated),
             "unlocated": len(unlocated), "unlocated_examples": unlocated[:5],
             "avg_tokens": round(statistics.mean(tokens)) if tokens else 0,
             "p50_tokens": percentile(tokens, 0.5), "p95_tokens": percentile(tokens, 0.95)}
    return ranges, stats


def block_range(block: dict, ranges: dict[str, Range | None]) -> Range | None:
    """A context block's range. A truncated block covers only the text that survived the budget."""
    full = ranges.get(block["id"])
    if not full or not block.get("truncated"):
        return full
    slug, start, end = full
    return (slug, start, min(end, start + len(norm(block.get("text") or ""))))
