"""Retrieval evaluation on golden set v3, for Python and JS, in two steps.

python scripts/eval_golden_v3.py --retrieve [--device cpu]   # needs the embedding model: save the ranked chunks
python scripts/eval_golden_v3.py                             # no model: score the saved chunks, write the report
python scripts/eval_golden_v3.py --unlabelled                # no model: top-5 chunks without a label, for review

The steps are separate so that a corrected label only needs the second one.
"""
import argparse
import json
import platform
from collections import defaultdict
from datetime import datetime

import numpy as np

from documentor.config import load_config, resolve
from documentor.evaluation import load_jsonl

RUNS = "eval/results/retrieval_v3_runs.json"
REPORT = "eval/results/retrieval_v3"
GOLDEN = "eval/golden_v3/retrieval.jsonl"
MODES = ("hybrid", "dense", "bm25")
DEPTH = 20
METRICS = ("recall", "precision", "rr", "span_iou")


def retrieve(cfg: dict) -> None:
    from documentor.retrieval.dense import search

    lines = load_jsonl(resolve(GOLDEN))
    out = {"created": datetime.now().isoformat(timespec="seconds"), "model": cfg["embedding"]["model"],
           "revision": cfg["embedding"]["revision"], "strategy": cfg["retrieval"]["strategy"], "depth": DEPTH,
           "device": cfg["embedding"]["device"], "machine": platform.processor() or platform.machine(), "runs": {}}
    search(lines[0]["question"], k=DEPTH, mode="hybrid", rerank=False)  # loads the model, so it doesn't count as latency
    for mode in MODES:
        rows = {}
        for line in lines:
            timings: dict = {}
            hits = search(line["question"], k=DEPTH, language=line["language"], mode=mode, rerank=False, timings=timings)
            rows[line["id"]] = {"question": line["question"], "ms": timings["total_ms"],
                                "hits": [{f: h.get(f) for f in ("id", "score", "dense_rank", "bm25_rank")} for h in hits]}
        out["runs"][mode] = rows
        print(f"{mode}: {len(rows)} questions", flush=True)
    path = resolve(RUNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {path}")


def load_scored(cfg: dict) -> tuple[list[dict], dict, dict, dict]:
    """(golden lines, saved runs, corpus, scores[mode][question id][k])."""
    from build_golden_v3 import load_corpus

    from documentor.evaluation.golden_v3 import quote_ranges
    from documentor.evaluation.span_metrics import GoldQuestion, question_metrics

    ce = cfg["evaluation"]["chunking_eval"]
    lines, saved, corpus = load_jsonl(resolve(GOLDEN)), json.loads(resolve(RUNS).read_text()), load_corpus(cfg)
    scores: dict = {mode: {} for mode in saved["runs"]}
    for line in lines:
        c = corpus[line["language"]]
        gold = GoldQuestion(line["id"], list(quote_ranges(line, c["norm"]).values()))
        for mode, rows in saved["runs"].items():
            row = rows.get(line["id"])
            if row is None or row["question"] != line["question"]:
                raise SystemExit(f"{line['id']}: not in the saved run, or its question has changed. Run --retrieve again.")
            units = [c["ranges"][h["id"]] for h in row["hits"]]
            scores[mode][line["id"]] = {k: question_metrics(units, gold, k, ce["relevance_ratio"]) for k in ce["ks"]}
    return lines, saved, corpus, scores


def interval(values, ce: dict) -> dict:
    """Mean with its 95% percentile bootstrap interval, from resampling questions."""
    values = np.asarray(values, dtype=float)
    picks = np.random.default_rng(ce["bootstrap_seed"]).integers(0, len(values), (ce["bootstrap_samples"], len(values)))
    lo, hi = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi), "clear": bool(lo > 0 or hi < 0)}


def values(scores: dict, ids: list[str], metric: str, k: int) -> np.ndarray:
    return np.array([float(scores[i][k][metric]) for i in ids])


def summary(scores: dict, ids: list[str], ks: list[int], ce: dict) -> dict:
    """The reciprocal rank at the largest k is the MRR."""
    return {f"{m}@{k}": interval(values(scores, ids, m, k), ce) for k in ks for m in METRICS + ("hit", "all_facets")}


def groups(lines: list[dict]) -> dict[str, list[str]]:
    out = defaultdict(list)
    for line in sorted(lines, key=lambda l: (l["language"] != "python", ("easy", "medium", "hard").index(l["difficulty"]))):
        lang, old = line["language"], line["source"] == "golden-v2"
        for name in (lang, f"{lang}, {line['difficulty']}", f"{lang}, {'the 60 v2 questions' if old else 'new questions'}"):
            out[name].append(line["id"])
    return dict(out)


def score(cfg: dict) -> None:
    ce = cfg["evaluation"]["chunking_eval"]
    ks, top = ce["ks"], max(ce["ks"])
    lines, saved, _, scores = load_scored(cfg)
    by_group = groups(lines)
    report = {"scored": datetime.now().isoformat(timespec="seconds"), "run": {k: v for k, v in saved.items() if k != "runs"},
              "ks": ks, "ratio": ce["relevance_ratio"], "groups": {}, "against_hybrid": {}, "latency_ms": {},
              "missed": {}, "per_question": scores}
    for mode in scores:
        report["groups"][mode] = {g: {"n": len(ids)} | summary(scores[mode], ids, ks, ce) for g, ids in by_group.items()
                                  if mode == "hybrid" or g in ("python", "js")}
        ms = sorted(r["ms"] for r in saved["runs"][mode].values())
        report["latency_ms"][mode] = {"p50": ms[len(ms) // 2], "p95": ms[int(0.95 * len(ms))]}
        report["missed"][mode] = [i for i in scores[mode] if scores[mode][i][5]["recall"] == 0]
        if mode != "hybrid":
            report["against_hybrid"][mode] = {
                lang: {m: interval(values(scores["hybrid"], by_group[lang], m, top if m == "rr" else 5)
                                   - values(scores[mode], by_group[lang], m, top if m == "rr" else 5), ce) for m in METRICS}
                for lang in cfg["corpus"]["languages"]}
    resolve(f"{REPORT}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    text = render(report)
    resolve(f"{REPORT}.md").write_text(text, encoding="utf-8")
    print(text)


def cell(s: dict, key: str) -> str:
    return f"{s[key]['mean']:.3f} [{s[key]['lo']:.2f}, {s[key]['hi']:.2f}]"


def render(report: dict) -> str:
    top, keys = max(report["ks"]), ["recall@5", "precision@5", f"rr@{max(report['ks'])}", "span_iou@5", "all_facets@5"]
    head = f"| Recall@5 | Precision@5 | MRR@{top} | Span IoU@5 | All facts found@5 |\n"
    out = [f"# Retrieval on golden set v3\n\nIndex: {report['run']['strategy']} chunks, `{report['run']['model']}`. "
           "Mean [95% bootstrap interval over questions].\n", f"| Retriever | Docs | n {head}|---|---|---|---|---|---|---|---|"]
    for mode, by_group in report["groups"].items():
        for lang in ("python", "js"):
            s = by_group[lang]
            out.append(f"| {mode} | {lang} | {s['n']} | " + " | ".join(cell(s, k) for k in keys) + " |")
    out += [f"\n## Hybrid by group\n\n| Group | n {head}|---|---|---|---|---|---|---|"]
    out += [f"| {g} | {s['n']} | " + " | ".join(cell(s, k) for k in keys) + " |" for g, s in report["groups"]["hybrid"].items()]
    ks = report["ks"]
    out += ["\n## Hybrid at each k\n\n| Docs | k | Recall | Precision | Hit |\n|---|---|---|---|---|"]
    out += [f"| {lang} | {k} | " + " | ".join(f"{report['groups']['hybrid'][lang][f'{m}@{k}']['mean']:.3f}"
                                             for m in ("recall", "precision", "hit")) + " |" for lang in ("python", "js") for k in ks]
    out += ["\n## Hybrid minus the other retriever (paired)\n\n| Against | Docs | Recall@5 | Precision@5 | MRR | Span IoU@5 |\n|---|---|---|---|---|---|"]
    out += [f"| {mode} | {lang} | " + " | ".join(f"{b['mean']:+.3f} [{b['lo']:+.2f}, {b['hi']:+.2f}]{' clear' if b['clear'] else ''}"
                                                 for b in cells.values()) + " |"
            for mode, by_lang in report["against_hybrid"].items() for lang, cells in by_lang.items()]
    out += ["\n## No evidence in the top 5\n"] + [f"- {mode}: {', '.join(ids) or 'none'}" for mode, ids in report["missed"].items()]
    out += ["\n## Latency on the machine of the run\n"] + [f"- {mode}: p50 {v['p50']} ms, p95 {v['p95']} ms"
                                                           for mode, v in report["latency_ms"].items()]
    return "\n".join(out) + "\n"


def unlabelled(cfg: dict) -> None:
    """Top-5 chunks that count as misses and are not known partial evidence. A label may be missing for these."""
    from documentor.evaluation.golden_v2 import quote_range
    from documentor.evaluation.golden_v3 import quote_ranges, touches_gold

    lines, saved, corpus, _ = load_scored(cfg)
    partial = defaultdict(list)
    for p in load_jsonl(resolve("eval/golden_v3/partial_evidence.jsonl")):
        partial[p["item_id"]].append(p)
    rows = []
    for line in lines:
        c = corpus[line["language"]]
        known = [s for alts in quote_ranges(line, c["norm"]).values() for s in alts]
        known += [quote_range(p, c["norm"])[0] for p in partial[line["id"]]]
        for mode, run in saved["runs"].items():
            for rank, hit in enumerate(run[line["id"]]["hits"][:5], 1):
                if not touches_gold(c["ranges"][hit["id"]], known):
                    rows.append({"item_id": line["id"], "mode": mode, "rank": rank, "chunk_id": hit["id"]})
    path = resolve(f"{REPORT}_unlabelled.jsonl")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    pairs = {(r["item_id"], r["chunk_id"]) for r in rows}
    print(f"{len(pairs)} unlabelled question-chunk pairs on {len({q for q, _ in pairs})} questions -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieve", action="store_true", help="run the retrievers and save the ranked chunks")
    parser.add_argument("--unlabelled", action="store_true", help="list top-5 chunks without a label")
    parser.add_argument("--device", help="force the embedder onto this device, for example cpu")
    args = parser.parse_args()
    cfg = load_config()
    if args.device:
        cfg["embedding"]["device"] = args.device
    (retrieve if args.retrieve else unlabelled if args.unlabelled else score)(cfg)


if __name__ == "__main__":
    main()
