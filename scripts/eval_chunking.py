"""Phase 7: compare chunking strategies on golden set v2 with facet recall, precision and span metrics.

Retrieval only: no Groq calls and no judge. Every unit and every gold quote is placed on the same ruler
(character offsets in the whitespace-normalized page), so chunkers that ignore sections are judged fairly.
"""
import argparse
import json
import os
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime

from eval_retrieval import is_identifier, percentile

from documentor.config import load_config, resolve
from documentor.evaluation import first_hit_rank, is_hit
from documentor.evaluation.golden_v2 import V2_SOURCE, corpus_warning, golden_stats, has_code, load_golden_v2
from documentor.evaluation.span_metrics import GoldQuestion, norm, paired_bootstrap, question_metrics, summarize
from documentor.evaluation.units import block_range, unit_key, unit_ranges
from documentor.generation.prompt import build_context
from documentor.ingest import chunker
from documentor.ingest.loader import load_pages
from documentor.retrieval.dense import search

# Phase 4, README row 3 (recursive · hybrid, k=5): 28 of 30 section hits, MRR 0.780.
PHASE4_HITS, PHASE4_QUESTIONS, PHASE4_MRR = 28, 30, 0.780
BOOT_METRICS = ("recall", "precision", "span_iou", "rr")  # rr is taken at the largest k


@dataclass
class ConfigRun:
    strategy: str
    mode: str
    questions: dict[str, dict] = field(default_factory=dict)  # qid -> scores and the ranked units
    results: dict[str, list[dict]] = field(default_factory=dict)
    ms: list[int] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.strategy} · {self.mode}"


def label(strategy: str, mode: str) -> str:
    return f"{strategy} · {mode}"


def result_ranges(results: list[dict], ranges: dict, key: str, strategy: str) -> list:
    missing = [r.get(key) for r in results if r.get(key) not in ranges]
    if missing:
        raise SystemExit(f"{strategy}: search() returned unit ids that the chunker doesn't produce: {missing[:5]}. "
                         "The store was built from different pages or chunker code; re-ingest before evaluating.")
    return [ranges[r[key]] for r in results]


def score_question(results: list[dict], ranges: dict, strategy: str, gold: GoldQuestion, ks: list[int],
                   ratio: float, context_fn, gen: dict) -> dict:
    units = result_ranges(results, ranges, unit_key(strategy), strategy)
    by_k = {k: question_metrics(units, gold, k, ratio) | {"tokens": sum(r.get("tokens") or 0 for r in results[:k])}
            for k in ks}
    _, blocks = context_fn(results, gen["context_max_tokens"], gen["budget_encoding"])
    ctx_units = [block_range(b, ranges) for b in blocks]
    ctx = question_metrics(ctx_units, gold, max(1, len(ctx_units)), ratio)
    return {"by_k": by_k, "ranges": units, "returned": len(results),
            "ctx": {"recall": ctx["recall"], "hit": ctx["hit"], "blocks": len(blocks),
                    "tokens": sum(b["tokens"] for b in blocks), "truncated": any(b["truncated"] for b in blocks)},
            "units": [{"rank": r.get("rank"), "id": r.get(unit_key(strategy)), "page_slug": r.get("page_slug"),
                       "heading_path": r.get("heading_path"), "tokens": r.get("tokens"), "range": u,
                       "text200": (r.get("text") or "")[:200]} for r, u in zip(results, units)]}


def run_config(strategy: str, mode: str, lines: list[dict], gold: dict[str, GoldQuestion], ranges: dict, cfg: dict,
               ks: list[int], ratio: float, search_fn=search, context_fn=build_context) -> ConfigRun:
    run = ConfigRun(strategy, mode)
    for line in lines:
        timings: dict = {}
        results = search_fn(line["question"], strategy, k=max(ks), language="python", mode=mode, rerank=False,
                            timings=timings)
        run.results[line["id"]] = results
        run.questions[line["id"]] = score_question(results, ranges, strategy, gold[line["id"]], ks, ratio, context_fn,
                                                   cfg["generation"])
        run.ms.append(timings.get("total_ms", 0))
    return run


def summarize_run(run: ConfigRun, ks: list[int]) -> dict:
    rows = list(run.questions.values())
    out = {"label": run.label, "strategy": run.strategy, "mode": run.mode}
    for k in ks:
        s = summarize([q["by_k"][k] for q in rows])
        out[k] = s | {"tokens": round(sum(q["by_k"][k]["tokens"] for q in rows) / len(rows))}
    top = max(ks)
    out["mrr"] = out[top]["rr"]
    out["ctx_recall"] = sum(q["ctx"]["recall"] for q in rows) / len(rows)
    out["ctx_hit"] = sum(q["ctx"]["hit"] for q in rows) / len(rows)
    out["ctx_tokens"] = round(sum(q["ctx"]["tokens"] for q in rows) / len(rows))
    out["returned"] = sum(q["returned"] for q in rows) / len(rows)
    warm = run.ms[1:]  # the first query of a config pays for loading
    out["p50_ms"], out["p95_ms"] = percentile(warm, 0.5), percentile(warm, 0.95)
    return out


def section_check(run: ConfigRun, lines: list[dict], k: int = 5) -> dict:
    """The old section-based R@5 and MRR on the golden-v1 questions, from the same ranked lists."""
    v1 = [line for line in lines if line.get("source") != V2_SOURCE]
    ranks = {line["id"]: first_hit_rank(run.results[line["id"]][:k], line) for line in v1}
    hits = sum(r is not None for r in ranks.values())
    return {"questions": len(v1), "hits": hits, "r5": hits / len(v1) if v1 else 0.0,
            "mrr": sum(1 / r for r in ranks.values() if r) / len(v1) if v1 else 0.0, "ranks": ranks}


def check_reproducibility(check: dict, hits: int = PHASE4_HITS, questions: int = PHASE4_QUESTIONS,
                          mrr: float = PHASE4_MRR) -> None:
    if check["questions"] != questions or check["hits"] != hits or round(check["mrr"], 3) != round(mrr, 3):
        raise SystemExit(f"Reproducibility check failed: recursive · hybrid section R@5 {check['hits']}/{check['questions']}, "
                         f"MRR {check['mrr']:.3f}; Phase 4 measured {hits}/{questions} and MRR {mrr:.3f}. "
                         "Retrieval changed, so the comparison would not be comparable. Stopping.")


def agreement(run: ConfigRun, lines: list[dict], check: dict, k: int = 5) -> list[dict]:
    """Golden-v1 questions where the section label and the evidence spans disagree about hit@5."""
    out = []
    for line in lines:
        if line.get("source") == V2_SOURCE:
            continue
        qid = line["id"]
        old = check["ranks"][qid] is not None
        new = run.questions[qid]["by_k"][k]["hit"]
        if old == new:
            continue
        units = run.questions[qid]["units"][:k]
        if old:
            u = units[check["ranks"][qid] - 1]
            reason = (f"section hit at rank {check['ranks'][qid]} ({u['page_slug']} | {u['heading_path']}), "
                      "but no top-5 unit holds enough of a quote")
        else:
            rank = run.questions[qid]["by_k"][k]["first_rank"]
            u = units[rank - 1]
            reason = (f"evidence at rank {rank} ({u['page_slug']} | {u['heading_path']}) under a heading "
                      "the section label doesn't name")
        out.append({"id": qid, "old_hit": old, "new_hit": new, "reason": reason})
    return out


def per_question_values(run: ConfigRun, metric: str, k: int, ids: list[str]) -> list[float]:
    return [float(run.questions[qid]["by_k"][k][metric]) for qid in ids]


def bootstrap_all(runs: dict[str, ConfigRun], base: str, ids: list[str], k: int, top: int, n: int, seed: int) -> dict:
    out = {}
    for name, run in runs.items():
        if name == base:
            continue
        out[name] = {}
        for metric in BOOT_METRICS:
            at = top if metric == "rr" else k
            out[name][metric] = paired_bootstrap(per_question_values(runs[base], metric, at, ids),
                                                 per_question_values(run, metric, at, ids), n=n, seed=seed)
    return out


def group_means(run: ConfigRun, ids: list[str], k: int) -> dict:
    if not ids:
        return {"n": 0, "recall": None, "precision": None, "span_iou": None}
    rows = [run.questions[qid]["by_k"][k] for qid in ids]
    return {"n": len(ids), **{m: sum(r[m] for r in rows) / len(rows) for m in ("recall", "precision", "span_iou")}}


def breakdowns(runs: dict[str, ConfigRun], lines: list[dict], k: int) -> dict:
    groups = {
        "single-facet": [l["id"] for l in lines if len(l["facets"]) == 1],
        "multi-facet": [l["id"] for l in lines if len(l["facets"]) > 1],
        "identifier": [l["id"] for l in lines if is_identifier(l)],
        "other": [l["id"] for l in lines if not is_identifier(l)],
        "golden-v1": [l["id"] for l in lines if l.get("source") != V2_SOURCE],
        "claude-drafted-v2": [l["id"] for l in lines if l.get("source") == V2_SOURCE],
    }
    facets = [(l["id"], i, has_code(f)) for l in lines for i, f in enumerate(l["facets"])]
    out = {"groups": {}, "facets": {}}
    for name, run in runs.items():
        out["groups"][name] = {g: group_means(run, ids, k) for g, ids in groups.items()}
        covered = lambda qid, i: i in run.questions[qid]["by_k"][k]["covered_facets"]
        code = [covered(q, i) for q, i, c in facets if c]
        prose = [covered(q, i) for q, i, c in facets if not c]
        out["facets"][name] = {"code": {"n": len(code), "covered": sum(code) / len(code) if code else None},
                               "prose": {"n": len(prose), "covered": sum(prose) / len(prose) if prose else None}}
    out["group_ids"] = {g: len(ids) for g, ids in groups.items()}
    return out


def sensitivity(runs: dict[str, ConfigRun], gold: dict[str, GoldQuestion], ratios: list[float], k: int) -> dict:
    out = {}
    for ratio in ratios:
        out[str(ratio)] = {}
        for name, run in runs.items():
            rows = [question_metrics(q["ranges"], gold[qid], k, ratio) for qid, q in run.questions.items()]
            out[str(ratio)][name] = {"recall": sum(r["recall"] for r in rows) / len(rows),
                                     "precision": sum(r["precision"] for r in rows) / len(rows)}
    orders = {}
    for metric in ("recall", "precision"):
        orders[metric] = {ratio: sorted(cells, key=lambda n: -cells[n][metric]) for ratio, cells in out.items()}
    holds = {m: len({tuple(o) for o in by_ratio.values()}) == 1 for m, by_ratio in orders.items()}
    return {"by_ratio": out, "orders": orders, "ranking_holds": holds}


def fmt_ci(b: dict) -> str:
    return f"Δ {b['diff']:+.3f}, 95% CI [{b['lo']:+.3f}, {b['hi']:+.3f}]"


def recommend(base: dict, challengers: list[dict], max_ratio: float) -> dict:
    """Keep the baseline unless a challenger clearly gains recall@5, isn't clearly worse on span IoU@5,
    and sends at most `max_ratio` times the baseline's tokens@5.
    `base` and each challenger carry label, recall, precision, span_iou, tokens; challengers also carry boot."""
    def verdict(c):
        reasons = []
        if not (c["boot"]["recall"]["clear"] and c["boot"]["recall"]["diff"] > 0):
            reasons.append("its recall@5 gain is within noise" if c["boot"]["recall"]["diff"] > 0 else "no recall@5 gain")
        if c["boot"]["span_iou"]["clear"] and c["boot"]["span_iou"]["diff"] < 0:
            reasons.append("its span IoU@5 is clearly lower")
        if c["tokens"] > max_ratio * base["tokens"]:
            reasons.append(f"it sends {c['tokens'] / base['tokens']:.2f}× the tokens (cap {max_ratio}×)")
        return reasons

    def sentence(c, outcome):
        b = c["boot"]
        return (f"{c['label']}: R@5 {c['recall']:.2f} vs {base['recall']:.2f} ({fmt_ci(b['recall'])}), "
                f"P@5 {c['precision']:.2f} vs {base['precision']:.2f} ({fmt_ci(b['precision'])}), "
                f"IoU@5 {c['span_iou']:.3f} vs {base['span_iou']:.3f} ({fmt_ci(b['span_iou'])}), "
                f"tokens@5 {c['tokens']:,} vs {base['tokens']:,} → {outcome}")

    if not challengers:
        return {"decision": "keep", "config": base["label"], "sentence": f"{base['label']}: no challengers → keep"}
    passing = [c for c in challengers if not verdict(c)]
    if passing:
        best = max(passing, key=lambda c: c["boot"]["recall"]["diff"])
        return {"decision": "switch", "config": best["label"], "sentence": sentence(best, f"switch to {best['label']}")}
    best = max(challengers, key=lambda c: (c["recall"], -c["tokens"]))
    why = "; ".join(verdict(best))
    return {"decision": "keep", "config": base["label"], "winner": best["label"],
            "sentence": sentence(best, f"keep {base['label']} ({why})")}


def review(lines: list[dict], n: int, seed: int = 0) -> None:
    unverified = [l for l in lines if not l.get("verified")]
    picked = random.Random(seed).sample(unverified, min(n, len(unverified)))
    print(f"{len(picked)} of {len(unverified)} verified: false questions (seed {seed}). "
          "Flip verified to true by hand only after reading.\n")
    for line in picked:
        print(f"## {line['id']}: {line['question']}")
        for f in line["facets"]:
            alt = f["any_of"][0]
            print(f"- {f['facet_id']} {f['facet']}\n  [{alt['slug']} | {alt.get('section') or '(page top)'}]\n"
                  f"  {norm(alt['quote'])}")
        print()


def num(v, spec=".2f") -> str:
    return "-" if v is None else format(v, spec)


def render(report: dict) -> str:
    ks, s = report["ks"], report["summaries"]
    lines = ["# Phase 7 chunking comparison", "",
             f"Corpus {report['corpus_commit'][:7]}, `{report['model']}` @ {report['revision'][:7]}, device "
             f"{report['device']} ({report['cpu_count']} cores), {report['golden']['questions']} questions, "
             f"{report['golden']['facets']} facets, relevance ratio {report['ratio']}. Retrieval only.", "",
             "## Recommendation", "", report["recommendation"]["sentence"], ""]
    for mode in report["modes"]:
        lines += [f"## Main table: {mode}", "",
                  "| Strategy | units | avg tokens | R@3 | R@5 | R@8 | P@3 | P@5 | P@8 | Hit@5 | MRR | Span IoU@5 | "
                  "Ctx recall | tokens@5 | returned@8 | p95 ms |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for strategy in report["strategies"]:
            r, u = s[label(strategy, mode)], report["unit_stats"][strategy]
            lines.append(f"| {strategy} | {u['units']:,} | {u['avg_tokens']} | {r[3]['recall']:.2f} | {r[5]['recall']:.2f} | "
                         f"{r[8]['recall']:.2f} | {r[3]['precision']:.2f} | {r[5]['precision']:.2f} | {r[8]['precision']:.2f} | "
                         f"{r[5]['hit']:.2f} | {r['mrr']:.3f} | {r[5]['span_iou']:.3f} | {r['ctx_recall']:.2f} | "
                         f"{r[5]['tokens']:,} | {r['returned']:.1f} | {num(r['p95_ms'], ',.0f')} |")
        lines.append("")
    lines += ["## Details (all configs)", "",
              "| Config | AllFacets@5 | Span R@5 | Span P@5 | Span R@8 | Span P@8 | Span IoU@3 | Span IoU@8 | Ctx hit | "
              "tokens in context | tokens@3 | tokens@8 | p50 ms |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in s.items():
        lines.append(f"| {name} | {r[5]['all_facets']:.2f} | {r[5]['span_recall']:.3f} | {r[5]['span_precision']:.3f} | "
                     f"{r[8]['span_recall']:.3f} | {r[8]['span_precision']:.3f} | {r[3]['span_iou']:.3f} | {r[8]['span_iou']:.3f} | "
                     f"{r['ctx_hit']:.2f} | {r['ctx_tokens']:,} | {r[3]['tokens']:,} | {r[8]['tokens']:,} | {num(r['p50_ms'], ',.0f')} |")
    lines += ["", f"## Paired bootstrap against {report['baseline']} ({report['bootstrap_samples']:,} resamples, seed "
              f"{report['bootstrap_seed']})", "",
              "| Config | recall@5 | precision@5 | span IoU@5 | reciprocal rank |", "|---|---|---|---|---|"]
    for name, b in report["bootstrap"].items():
        cells = [f"{fmt_ci(b[m])} {'clear' if b[m]['clear'] else 'within noise'}" for m in BOOT_METRICS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    br = report["breakdowns"]
    hybrid = [label(st, "hybrid") for st in report["strategies"] if label(st, "hybrid") in s]
    lines += ["", "## Breakdowns (hybrid, k = 5: recall / precision / span IoU)", "",
              "| Group | n | " + " | ".join(hybrid) + " |", "|---|---|" + "---|" * len(hybrid)]
    for g, n in br["group_ids"].items():
        cells = [f"{num(br['groups'][h][g]['recall'])} / {num(br['groups'][h][g]['precision'])} / "
                 f"{num(br['groups'][h][g]['span_iou'], '.3f')}" for h in hybrid]
        lines.append(f"| {g} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "Facet coverage at k = 5, code evidence vs prose:", "",
              "| Facets | n | " + " | ".join(hybrid) + " |", "|---|---|" + "---|" * len(hybrid)]
    for kind in ("code", "prose"):
        n = br["facets"][hybrid[0]][kind]["n"]
        lines.append(f"| {kind} | {n} | " + " | ".join(num(br['facets'][h][kind]['covered']) for h in hybrid) + " |")
    sens = report["sensitivity"]
    lines += ["", "## Sensitivity (hybrid, k = 5: recall / precision)", "",
              "| Ratio | " + " | ".join(hybrid) + " |", "|---|" + "---|" * len(hybrid)]
    for ratio, cells in sorted(sens["by_ratio"].items()):
        lines.append(f"| {ratio} | " + " | ".join(f"{cells[h]['recall']:.2f} / {cells[h]['precision']:.2f}" for h in hybrid) + " |")
    for metric, holds in sens["ranking_holds"].items():
        orders = "; ".join(f"{ratio}: " + " > ".join(o) for ratio, o in sorted(sens["orders"][metric].items()))
        lines.append(f"\n{metric}: ranking {'holds' if holds else 'changes'} across ratios ({orders}).")
    rep = report["reproducibility"]
    lines += ["", "## Reproducibility and agreement", "",
              f"Old section-based R@5 for {report['baseline']} on the {rep['questions']} golden-v1 questions: "
              f"{rep['hits']}/{rep['questions']} ({rep['r5']:.2f}), MRR {rep['mrr']:.3f}. Phase 4: "
              f"{PHASE4_HITS}/{PHASE4_QUESTIONS}, MRR {PHASE4_MRR:.3f}. Passed.", ""]
    lines += [f"- {a['id']}: old {'hit' if a['old_hit'] else 'miss'}, new {'hit' if a['new_hit'] else 'miss'}. {a['reason']}."
              for a in report["agreement"]] or ["- No disagreements."]
    lines += ["", "## Units", "", "| Strategy | units | located | unlocated | avg tokens | p50 | p95 |", "|---|---|---|---|---|---|---|"]
    for st, u in report["unit_stats"].items():
        lines.append(f"| {st} | {u['units']:,} | {u['located']:,} | {u['unlocated']} | {u['avg_tokens']} | {u['p50_tokens']} | {u['p95_tokens']} |")
    lines += ["", "## Per question (hybrid: first relevant rank in the top 8, facets covered at k = 5)", "",
              "| ID | facets | " + " | ".join(hybrid) + " |", "|---|---|" + "---|" * len(hybrid)]
    for qid, row in report["per_question_table"].items():
        lines.append(f"| {qid} | {row['facets']} | " + " | ".join(row[h] for h in hybrid) + " |")
    return "\n".join(lines) + "\n"


def per_question_table(runs: dict[str, ConfigRun], lines: list[dict], k: int, top: int) -> dict:
    out = {}
    for line in lines:
        row = {"facets": len(line["facets"])}
        for name, run in runs.items():
            if run.mode != "hybrid":
                continue
            q = run.questions[line["id"]]
            first = q["by_k"][top]["first_rank"]
            row[name] = f"{first or '-'} · {len(q['by_k'][k]['covered_facets'])}/{len(line['facets'])}"
        out[line["id"]] = row
    return out


def challenger_rows(summaries: dict, boots: dict, base: str, k: int) -> tuple[dict, list[dict]]:
    pick = lambda name: {"label": name, "recall": summaries[name][k]["recall"], "precision": summaries[name][k]["precision"],
                         "span_iou": summaries[name][k]["span_iou"], "tokens": summaries[name][k]["tokens"]}
    challengers = [pick(name) | {"boot": boots[name]} for name in boots if summaries[name]["mode"] == "hybrid"]
    return pick(base), challengers


def main() -> None:
    cfg = load_config()
    ev = cfg["evaluation"]
    ce = ev["chunking_eval"]
    ap = argparse.ArgumentParser(description="Phase 7 chunking comparison on golden set v2 (retrieval only).")
    ap.add_argument("--validate", action="store_true", help="check the golden set against the corpus and exit")
    ap.add_argument("--strategies", default=",".join(ce["strategies"]))
    ap.add_argument("--modes", default=",".join(ce["modes"]))
    ap.add_argument("--ks", default=",".join(map(str, ce["ks"])))
    ap.add_argument("--device", help="force the embedder onto this device, for example cpu")
    ap.add_argument("--review", type=int, metavar="N", help="print N random unverified questions and exit")
    args = ap.parse_args()
    lines_raw = [json.loads(l) for l in open(resolve(ev["retrieval_golden_path"])) if l.strip()]
    if args.review:
        review(lines_raw, args.review, ce["bootstrap_seed"])
        return
    if args.device:
        cfg["embedding"]["device"] = args.device
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    ks = sorted(int(k) for k in args.ks.split(","))
    k5, top, ratio = (5 if 5 in ks else ks[0]), max(ks), ce["relevance_ratio"]
    base = label(ce["baseline"]["strategy"], ce["baseline"]["mode"])

    meta = json.loads(resolve(ev["retrieval_golden_meta"]).read_text())
    warning = corpus_warning(meta)
    if warning:
        print(warning)
    chunker.TOKENIZER_NAME = cfg["embedding"]["tokenizer"]
    pages = load_pages(cfg, ["python"], chunker.count_tokens, write=False)
    pages_norm = {p["slug"]: norm(p["text"]) for p in pages}
    lines, questions, problems = load_golden_v2(resolve(ev["retrieval_golden_path"]), pages_norm)
    stats = golden_stats(lines)
    print(f"golden v2: {stats['questions']} questions ({stats['golden_v1']} golden-v1), {stats['facets']} facets, "
          f"{stats['quotes']} quotes, {stats['auto_duplicates']} auto-duplicates, {stats['multi_facet']} multi-facet "
          f"questions, {stats['unverified']} verified: false; corpus {meta['corpus_commit'][:12]}"
          f"{' (matches data/raw)' if not warning else ''}")
    for problem in problems:
        print(f"PROBLEM {problem}")
    if problems:
        sys.exit(2)
    print("problems: 0")
    if args.validate:
        return
    if base not in [label(s, m) for s in strategies for m in modes]:
        sys.exit(f"The baseline {base} must be part of the run.")
    gold = {q.qid: q for q in questions}

    ranges, unit_stats = {}, {}
    for strategy in strategies:
        ranges[strategy], unit_stats[strategy] = unit_ranges(strategy, cfg, pages)
        u = unit_stats[strategy]
        print(f"units {strategy}: {u['units']:,}, located {u['located']:,}, unlocated {u['unlocated']}, "
              f"avg {u['avg_tokens']} tokens, p95 {u['p95_tokens']}")
        if u["unlocated"]:
            print(f"  unlocated (counted as non-relevant): {u['unlocated_examples']}")

    configs = [(s, m) for s in strategies for m in modes]
    configs.sort(key=lambda c: label(*c) != base)  # the baseline first, so a failed check stops early
    runs: dict[str, ConfigRun] = {}
    summaries: dict[str, dict] = {}
    for i, (strategy, mode) in enumerate(configs, 1):
        print(f"[{i}/{len(configs)}] {label(strategy, mode)}", flush=True)
        run = run_config(strategy, mode, lines, gold, ranges[strategy], cfg, ks, ratio)
        runs[run.label] = run
        summaries[run.label] = s = summarize_run(run, ks)
        print(f"  R@5 {s[k5]['recall']:.2f} P@5 {s[k5]['precision']:.2f} Hit@5 {s[k5]['hit']:.2f} MRR {s['mrr']:.3f} "
              f"IoU@5 {s[k5]['span_iou']:.3f} ctx {s['ctx_recall']:.2f} tokens@5 {s[k5]['tokens']:,} "
              f"p95 {num(s['p95_ms'], ',.0f')} ms", flush=True)
        if run.label == base:
            check = section_check(run, lines)
            print(f"  reproducibility: section R@5 {check['hits']}/{check['questions']}, MRR {check['mrr']:.3f}", flush=True)
            check_reproducibility(check)

    ids = [line["id"] for line in lines]
    boots = bootstrap_all(runs, base, ids, k5, top, ce["bootstrap_samples"], ce["bootstrap_seed"])
    base_row, challengers = challenger_rows(summaries, boots, base, k5)
    hybrid_runs = {n: r for n, r in runs.items() if r.mode == "hybrid"}
    ordered = {label(s, m): summaries[label(s, m)] for m in modes for s in strategies}
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"), "corpus_commit": meta["corpus_commit"],
        "model": cfg["embedding"]["model"], "revision": cfg["embedding"].get("revision") or "", "device": cfg["embedding"]["device"],
        "cpu_count": os.cpu_count(), "ks": ks, "ratio": ratio, "strategies": strategies, "modes": modes, "baseline": base,
        "bootstrap_samples": ce["bootstrap_samples"], "bootstrap_seed": ce["bootstrap_seed"],
        "config": {"chunking": cfg["chunking"], "chunking_eval": ce, "retrieval": cfg["retrieval"]},
        "golden": stats, "unit_stats": unit_stats, "summaries": ordered, "bootstrap": boots,
        "reproducibility": {k: v for k, v in check.items() if k != "ranks"},
        "agreement": agreement(runs[base], lines, check),
        "breakdowns": breakdowns(hybrid_runs, lines, k5),
        "sensitivity": sensitivity(hybrid_runs, gold, sorted({ratio, *ce["sensitivity_ratios"]}), k5),
        "recommendation": recommend(base_row, challengers, ce["max_token_ratio"]),
        "per_question_table": per_question_table(runs, lines, k5, top),
    }
    full = report | {"per_question": {name: {qid: {kk: v for kk, v in q.items() if kk != "ranges"}
                                             for qid, q in run.questions.items()} for name, run in runs.items()}}
    stamp = f"{datetime.now():%Y%m%d_%H%M}"
    out = resolve(f"eval/results/chunking_{stamp}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(full, indent=2, default=str))
    md = render(report)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    keep = ("timestamp", "corpus_commit", "model", "revision", "device", "ks", "ratio", "baseline", "golden",
            "unit_stats", "summaries", "bootstrap", "reproducibility", "recommendation")
    baseline_path = resolve("eval/baselines/chunking.json")
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(json.dumps({k: report[k] for k in keep}, indent=2, default=str) + "\n")
    print("\n" + md)
    print(f"Saved {out.relative_to(resolve('.'))}, {out.with_suffix('.md').name} and eval/baselines/chunking.json")


if __name__ == "__main__":
    main()
