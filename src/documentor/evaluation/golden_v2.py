"""Golden set v2: questions split into evidence facets, each with verbatim quotes from the cleaned docs."""
import json

from documentor.config import resolve
from documentor.evaluation import load_jsonl
from documentor.evaluation.span_metrics import GoldQuestion, Range, norm

V2_SOURCE = "claude-drafted-v2"


def quote_range(alt: dict, pages_norm: dict[str, str]) -> tuple[Range | None, str | None]:
    """The quote's place in its normalized page, or a problem when it is missing or not unique."""
    slug = alt.get("slug")
    page = pages_norm.get(slug)
    if page is None:
        return None, f"page {slug} is not in the corpus"
    quote = norm(alt.get("quote") or "")
    start = page.find(quote) if quote else -1
    if start < 0:
        return None, f"quote not found in {slug}: {quote[:60]!r}"
    if page.find(quote, start + 1) >= 0:
        return None, f"quote found more than once in {slug}: {quote[:60]!r}"
    return (slug, start, start + len(quote)), None


def load_golden_v2(path, pages_norm: dict[str, str]) -> tuple[list[dict], list[GoldQuestion], list[str]]:
    """Lines, GoldQuestion objects, and a list of problems (empty = valid)."""
    lines = load_jsonl(path)
    questions, problems, qids, fids = [], [], set(), set()
    for line in lines:
        qid = line.get("id")
        if qid in qids:
            problems.append(f"{qid}: duplicate question id")
        qids.add(qid)
        if not line.get("facets"):
            problems.append(f"{qid}: no facets")
        facets = []
        for facet in line.get("facets") or []:
            fid = facet.get("facet_id")
            if fid in fids:
                problems.append(f"{fid}: duplicate facet id")
            fids.add(fid)
            if not facet.get("any_of"):
                problems.append(f"{fid}: no alternatives")
            spans = []
            for alt in facet.get("any_of") or []:
                span, problem = quote_range(alt, pages_norm)
                if problem:
                    problems.append(f"{fid}: {problem}")
                else:
                    spans.append(span)
            facets.append(spans)
        questions.append(GoldQuestion(qid, facets))
    return lines, questions, problems


def golden_stats(lines: list[dict]) -> dict:
    facets = [f for line in lines for f in line.get("facets") or []]
    alts = [a for f in facets for a in f.get("any_of") or []]
    return {"questions": len(lines), "facets": len(facets), "quotes": len(alts),
            "auto_duplicates": sum(bool(a.get("auto_duplicate")) for a in alts),
            "multi_facet": sum(len(line.get("facets") or []) > 1 for line in lines),
            "golden_v1": sum(line.get("source") != V2_SOURCE for line in lines),
            "unverified": sum(not line.get("verified") for line in lines)}


def corpus_warning(meta: dict) -> str | None:
    """A warning when the downloaded docs are not the commit the golden set was built against."""
    have = json.loads(resolve("data/raw/manifest.json").read_text())["commit"]
    want = meta.get("corpus_commit")
    if have == want:
        return None
    return (f"WARNING: data/raw is at {have[:12]} but the golden set was built against {str(want)[:12]}. "
            "The quote check below decides whether the run can continue.")


def has_code(facet: dict) -> bool:
    return any("```" in (alt.get("quote") or "") for alt in facet.get("any_of") or [])
