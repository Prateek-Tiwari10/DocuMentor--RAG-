"""Validate eval/golden_v3/master.jsonl and derive the dataset of each test layer from its verified items.

python scripts/build_golden_v3.py --check    # validate only
python scripts/build_golden_v3.py            # validate, then write retrieval, generation, judge and pipeline files
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from documentor.config import load_config, resolve
from documentor.evaluation import golden_v3 as g
from documentor.evaluation import load_jsonl
from documentor.evaluation.span_metrics import locate_in_order, norm
from documentor.ingest.chunker import chunk_pages, make_embed_text
from documentor.ingest.loader import load_pages
from documentor.retrieval.bm25 import BM25Index

DIR = "eval/golden_v3"


def load_language(cfg: dict, lang: str) -> dict:
    """Raw and normalized page text by slug, the live chunker's chunks with their ranges, and a keyword index."""
    pages = load_pages(cfg, [lang], write=False)
    pages_norm = {p["slug"]: norm(p["text"]) for p in pages}
    chunks = {c["id"]: c for c in chunk_pages(pages, "recursive", cfg)[0]}
    by_page = defaultdict(list)
    for c in chunks.values():
        if not isinstance(c["heading_path"], str):
            c["heading_path"] = " > ".join(c["heading_path"])
        by_page[c["page_slug"]].append(c)
    ranges = {}
    for slug, mine in by_page.items():
        for c, span in zip(mine, locate_in_order(pages_norm[slug], [c["text"] for c in mine])):
            if span is None:
                raise ValueError(f"{lang}: chunk {c['id']} could not be placed in {slug}")
            ranges[c["id"]] = (slug, *span)
    texts = [make_embed_text(c.get("title") or "", c["heading_path"], c["text"], cfg["chunking"]["prepend_headings"])
             for c in chunks.values()]
    index = BM25Index(cfg["bm25"]["k1"], cfg["bm25"]["b"]).build(list(chunks), texts)
    return {"raw": {p["slug"]: p["text"] for p in pages}, "norm": pages_norm, "chunks": chunks, "ranges": ranges,
            "index": index}


def load_corpus(cfg: dict) -> dict[str, dict]:
    languages = cfg["corpus"]["languages"]
    with ProcessPoolExecutor(len(languages)) as pool:
        return dict(zip(languages, pool.map(load_language, [cfg] * len(languages), languages)))


def contexts_for(items: list[dict], corpus: dict, cfg: dict, partial: list[dict]) -> dict[str, tuple]:
    out, partial_of = {}, defaultdict(list)
    for p in partial:
        partial_of[p["item_id"]].append(p)
    for item in items:
        c = corpus[item["language"]]
        ranked = [cid for cid, _ in c["index"].top_n(item["question"], 40)]
        out[item["id"]] = g.build_context(item, c["chunks"], c["ranges"], c["norm"], ranked,
                                          cfg["generation"]["context_max_tokens"], cfg["generation"]["budget_encoding"],
                                          partial_of[item["id"]])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="validate only, write nothing")
    args = parser.parse_args()
    cfg = load_config()
    out = resolve(DIR)
    items = load_jsonl(out / "master.jsonl")
    partial = load_jsonl(out / "partial_evidence.jsonl")
    corpus = load_corpus(cfg)
    raw = {lang: c["raw"] for lang, c in corpus.items()}
    problems, warnings = g.validate(items, raw)
    problems += g.validate_partial(partial, items, raw)
    for lang, c in corpus.items():
        stored = json.loads((resolve(cfg["bm25"]["path"]) / f"recursive__BAAI-bge-m3__{lang}.json").read_text())
        if set(stored["ids"]) != set(c["chunks"]):
            problems.append(f"{lang}: the chunks differ from the live index")
    print("\n".join(f"WARNING {w}" for w in warnings))
    print("\n".join(f"PROBLEM {p}" for p in problems))
    print(f"{len(items)} items: {dict(Counter(i['status'] for i in items))}; {len(problems)} problems, "
          f"{len(warnings)} warnings")
    if problems:
        sys.exit(1)
    if args.check:
        return
    ready = g.verified(items)
    contexts = contexts_for(ready, corpus, cfg, partial)
    files = {"retrieval": g.retrieval_rows(items), "generation": g.generation_rows(items, contexts),
             "judge": g.judge_rows(items, contexts, load_jsonl(out / "judge_faults.jsonl")),
             "pipeline": g.pipeline_rows(items)}
    counts = {}
    for name, rows in files.items():
        (out / f"{name}.jsonl").write_text(g.dump_jsonl(rows), encoding="utf-8")
        counts[name] = dict(Counter(r["language"] for r in rows)) | {"total": len(rows)}
        print(f"{name:<11} {counts[name]}")
    commit = json.loads(resolve("data/raw/manifest.json").read_text())["commit"]
    meta = {"name": "DocuMentor golden set v3", "corpus_commit": commit, "chunking": "recursive",
            "status": dict(Counter(i["status"] for i in items)), "files": counts,
            "expected_behavior": dict(Counter(i["expected_behavior"] for i in ready)),
            "difficulty": dict(Counter(g.difficulty(i) for i in ready if g.answerable(i))),
            "audit": dict(Counter(i["review"]["audit"] for i in items))}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
