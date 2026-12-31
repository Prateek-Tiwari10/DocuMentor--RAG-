"""Golden set v3: one verified master file, from which the dataset of every test layer is derived.

master.jsonl holds the questions, evidence quotes, claims and review status. Only `verified` items reach the
derived files, so a test can never run on a question nobody has checked.
"""
import json
import random
import re
from collections import Counter, defaultdict

from documentor.evaluation import load_jsonl
from documentor.evaluation.golden import missing_identifiers
from documentor.evaluation.golden_v2 import quote_range
from documentor.evaluation.span_metrics import Range, coverage, norm, overlap
from documentor.generation.llm import get_encoding
from documentor.generation.prompt import format_block

STATUSES = ("generated", "reviewed", "verified", "rejected")
BLOCKS = 5                # blocks per generation context, the same number the pipeline retrieves
MIN_OVERLAP = 0.5         # the Phase 7 relevance rule
JUDGE_LABELS = {          # what a correct judge must say about each kind of prepared answer
    "clean": {"faithfulness": "Y", "answer_relevancy": "Y", "citation_support": "Y"},
    "false_claims": {"faithfulness": "N", "answer_relevancy": "Y", "citation_support": "N"},
    "wrong_citations": {"faithfulness": "Y", "answer_relevancy": "Y", "citation_support": "N"},
    "off_topic": {"faithfulness": "Y", "answer_relevancy": "N", "citation_support": "Y"},
}


def answerable(item: dict) -> bool:
    return item["expected_behavior"] == "answer"


def verified(items: list[dict]) -> list[dict]:
    return [i for i in items if i["status"] == "verified"]


def dump_jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def difficulty(item: dict) -> str:
    """easy: one piece of evidence and the question names an API. medium: one piece, no API name. hard: several."""
    if len(item["facets"]) > 1:
        return "hard"
    named = re.search(r"\w+_\w+|\w+\(\)|[a-z]+[A-Z]\w+|[A-Z][a-z]+[A-Z]\w+|@\w+",
                      re.sub(r"Lang(Graph|Chain|Smith)|TypeScript|JavaScript", "", item["question"]))
    return "easy" if named else "medium"


# ---------------------------------------------------------------- validation

def validate(items: list[dict], pages: dict[str, dict[str, str]]) -> tuple[list[str], list[str]]:
    """(problems, warnings). `pages` maps language to {slug: raw page text}. Problems block the build."""
    problems, warnings = [], []
    pages_norm = {lang: {s: norm(t) for s, t in by_slug.items()} for lang, by_slug in pages.items()}
    for qid, n in Counter(i["id"] for i in items).items():
        if n > 1:
            problems.append(f"{qid}: duplicate id")
    seen = defaultdict(list)
    for item in items:
        qid, lang = item["id"], item["language"]
        review = item.get("review") or {}
        if item["status"] not in STATUSES:
            problems.append(f"{qid}: unknown status {item['status']!r}")
        if not all(review.get(k) for k in ("reviewer", "date")):
            problems.append(f"{qid}: no reviewer or date")
        if item["status"] == "rejected":
            if not review.get("notes"):
                problems.append(f"{qid}: rejected without a reason")
            continue
        seen[lang, norm(item["question"]).lower()].append(qid)
        if not answerable(item):
            for term in item["absent_terms"] or [""]:
                if not term:
                    problems.append(f"{qid}: no absent_terms to prove the docs don't cover it")
                    continue
                hits = [s for s, t in pages_norm[lang].items() if re.search(term, t, re.I)]
                if hits:
                    problems.append(f"{qid}: {term!r} does occur in {', '.join(hits[:3])}")
            continue
        facet_ids = {f["facet_id"] for f in item["facets"]}
        claimed = {c["facet_id"] for c in item["claims"]}
        problems += [f"{qid}: {f} has no claim" for f in sorted(facet_ids - claimed)]
        problems += [f"{qid}: claim points to unknown {f}" for f in sorted(claimed - facet_ids)]
        evidence = []
        for facet in item["facets"]:
            if not facet["any_of"]:
                problems.append(f"{facet['facet_id']}: no evidence")
            for alt in facet["any_of"]:
                _, problem = quote_range(alt, pages_norm[lang])
                if problem:
                    problems.append(f"{facet['facet_id']}: {problem}")
                evidence.append(alt["quote"])
        missing = missing_identifiers("\n".join(c["text"] for c in item["claims"]), "\n".join(evidence))
        if missing:
            warnings.append(f"{qid}: names in the claims but not in the evidence: {', '.join(missing)}")
    problems += [f"{', '.join(ids)}: same question twice" for ids in seen.values() if len(ids) > 1]
    return problems, warnings


def validate_partial(partial: list[dict], items: list[dict], pages: dict[str, dict[str, str]]) -> list[str]:
    """Partial evidence must belong to an answerable item and be verbatim, like the evidence itself."""
    by_id = {i["id"]: i for i in items if i["status"] != "rejected" and answerable(i)}
    problems = [f"partial evidence for unknown item {p['item_id']}" for p in partial if p["item_id"] not in by_id]
    for lang, by_slug in pages.items():
        mine = [p for p in partial if p["item_id"] in by_id and by_id[p["item_id"]]["language"] == lang]
        pages_norm = {s: norm(by_slug[s]) for s in {p["slug"] for p in mine} if s in by_slug}
        problems += [f"{p['item_id']}: partial evidence: {problem}" for p in mine
                     if (problem := quote_range(p, pages_norm)[1])]
    return problems


# ---------------------------------------------------------------- contexts for the generator test

def quote_ranges(item: dict, pages_norm: dict[str, str]) -> dict[str, list[Range]]:
    return {f["facet_id"]: [quote_range(a, pages_norm)[0] for a in f["any_of"]] for f in item["facets"]}


def covering_chunks(span: Range, ranges: dict[str, Range]) -> list[str]:
    """The fewest chunks that together hold the quote, picked greedily by how much new text each adds."""
    picked: list[str] = []
    near = {cid: r for cid, r in ranges.items() if r and overlap(r, span) > 0}
    while near:
        have = coverage([ranges[c] for c in picked], span)
        gain = {cid: coverage([ranges[c] for c in picked] + [r], span) - have for cid, r in near.items()}
        best = max(sorted(gain), key=lambda c: gain[c])
        if gain[best] < 0.05:
            break
        picked.append(best)
        del near[best]
    return picked


def touches_gold(chunk: Range, spans: list[Range]) -> bool:
    return any(overlap(chunk, s) >= MIN_OVERLAP * min(chunk[2] - chunk[1], s[2] - s[1]) for s in spans)


def number_blocks(ids: list[str], chunks: dict[str, dict]) -> list[dict]:
    return [{"n": n, "id": cid, "page_slug": chunks[cid]["page_slug"], "heading_path": chunks[cid]["heading_path"],
             "text": chunks[cid]["text"]} for n, cid in enumerate(ids, 1)]


def build_context(item: dict, chunks: dict[str, dict], ranges: dict[str, Range], pages_norm: dict[str, str],
                  ranked: list[str], max_tokens: int, encoding: str,
                  partial: list[dict] = ()) -> tuple[list[dict], dict[str, list[int]]]:
    """Gold chunks plus the keyword search's best non-gold chunks as distractors, shuffled with a fixed seed.
    Chunks with `partial` evidence are left out: a citation of one would be neither clearly right nor clearly wrong.
    Returns the numbered blocks and, per facet, the block numbers that may be cited for it."""
    enc = get_encoding(encoding)
    size = lambda cid: len(enc.encode(format_block(1, chunks[cid], chunks[cid]["text"]))) + 2
    spans = quote_ranges(item, pages_norm) if answerable(item) else {}
    gold: list[str] = []
    for alts in spans.values():
        gold += [c for c in covering_chunks(alts[0], ranges) if c not in gold]
    everything = [s for alts in spans.values() for s in alts] + [quote_range(p, pages_norm)[0] for p in partial]
    ids, used = list(gold), sum(size(c) for c in gold)
    for cid in ranked:
        if len(ids) >= max(BLOCKS, len(gold)):
            break
        if cid in ids or touches_gold(ranges[cid], everything) or used + size(cid) > max_tokens:
            continue
        ids.append(cid)
        used += size(cid)
    random.Random(item["id"]).shuffle(ids)
    blocks = number_blocks(ids, chunks)
    cite = {fid: [b["n"] for b in blocks if touches_gold(ranges[b["id"]], alts)
                  or b["id"] in covering_chunks(alts[0], ranges)] for fid, alts in spans.items()}
    return blocks, cite


# ---------------------------------------------------------------- the derived datasets

def base_fields(item: dict) -> dict:
    keep = {k: item[k] for k in ("id", "pair_id", "language", "question", "question_type", "expected_behavior")}
    return keep | ({"difficulty": difficulty(item)} if answerable(item) else {"refusal_kind": item["refusal_kind"]})


def retrieval_rows(items: list[dict]) -> list[dict]:
    """Recall, precision, MRR and span overlap: a question and the evidence a retriever must bring back."""
    return [base_fields(i) | {"verified": True, "source": i["origin"], "facets": i["facets"]}
            for i in verified(items) if answerable(i)]


def pipeline_rows(items: list[dict]) -> list[dict]:
    """End to end: what the whole system should answer, from which evidence, or that it should refuse."""
    rows = []
    for i in verified(items):
        row = base_fields(i)
        if answerable(i):
            row |= {"reference": i["reference"], "claims": i["claims"], "also_accept": i["also_accept"],
                    "facets": i["facets"]}
        rows.append(row)
    return rows


def generation_rows(items: list[dict], contexts: dict[str, tuple]) -> list[dict]:
    """The generator alone: a fixed context, the claims a good answer makes and the blocks that back each one."""
    rows = []
    for i in verified(items):
        blocks, cite = contexts[i["id"]]
        row = base_fields(i) | {"blocks": blocks}
        if answerable(i):
            row |= {"reference": i["reference"], "also_accept": i["also_accept"],
                    "claims": [c | {"citations": cite[c["facet_id"]]} for c in i["claims"]]}
        rows.append(row)
    return rows


def words(text: str) -> set[str]:
    return set(re.findall(r"\w{4,}", text.lower()))


def cited(claims: list[tuple[str, list[int]]]) -> str:
    return "\n\n".join(f"{text} {''.join(f'[{n}]' for n in nums)}".rstrip() for text, nums in claims)


def judge_rows(items: list[dict], contexts: dict[str, tuple], faults: list[dict]) -> list[dict]:
    """Prepared answers with known verdicts, four per base question, to measure whether the LLM judge is right.
    A wrong citation points to the unrelated block that shares the fewest words with the answer, because a block on a
    neighbouring topic can partly support it and make the expected "N" debatable."""
    by_id = {i["id"]: i for i in verified(items)}
    bases = [f for f in faults if f["base_id"] in by_id]
    rows = []
    for fault in bases:
        item = by_id[fault["base_id"]]
        blocks, cite = contexts[item["id"]]
        true = [(c["text"], cite[c["facet_id"]][:2]) for c in item["claims"]]
        gold = {n for nums in cite.values() for n in nums}
        about = words(" ".join(t for t, _ in true))
        wrong = [min((b for b in blocks if b["n"] not in gold), key=lambda b: (len(about & words(b["text"])), b["n"]))["n"]]
        same = [f["base_id"] for f in bases if by_id[f["base_id"]]["language"] == item["language"]]
        other = by_id[same[(same.index(item["id"]) + len(same) // 2) % len(same)]]
        o_blocks, o_cite = contexts[other["id"]]
        o_true = [(c["text"], o_cite[c["facet_id"]][:2]) for c in other["claims"]]
        variants = {"clean": (true, blocks),
                    "false_claims": (true[:1] + [(t, true[0][1]) for t in fault["false_claims"]], blocks),
                    "wrong_citations": ([(t, wrong) for t, _ in true], blocks),
                    "off_topic": (o_true, o_blocks)}
        for kind, (claims, ctx) in variants.items():
            rows.append({"id": f"{item['id']}.{kind}", "base_id": item["id"], "language": item["language"],
                         "question": item["question"], "kind": kind, "answer": cited(claims), "blocks": ctx,
                         "expected": JUDGE_LABELS[kind],
                         "expected_faithfulness": round(1 / 3, 3) if kind == "false_claims" else 1.0,
                         "false_claims": fault["false_claims"] if kind == "false_claims" else []})
    return rows
