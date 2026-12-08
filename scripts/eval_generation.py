"""Phase 8: generator eval on golden set v2 (60 Python questions) plus the 5 out-of-scope questions.

Day 1 generates the 65 answers with the production defaults and scores them in code only:
    python scripts/eval_generation.py --golden eval/golden_retrieval.jsonl
Day 2 (optional) adds RAGAS faithfulness from the saved answers, never regenerating them:
    python scripts/eval_generation.py --faithfulness --ids v1
"""
import argparse
import json
import statistics
import sys
from dataclasses import asdict
from datetime import datetime
from types import SimpleNamespace

from eval_retrieval import is_identifier

from documentor.config import load_config, resolve
from documentor.evaluation import load_jsonl
from documentor.evaluation.answer_metrics import OUTCOMES, score_answer, summarize
from documentor.evaluation.golden_v2 import V2_SOURCE, corpus_warning, golden_stats, load_golden_v2
from documentor.evaluation.ragas_eval import (BudgetExhausted, Sample, budget_message, budget_sleep, is_daily_limit,
                                              reset_hint, score_sample)
from documentor.evaluation.span_metrics import norm, paired_bootstrap
from documentor.evaluation.units import unit_ranges
from documentor.generation.llm import GroqLLM
from documentor.ingest import chunker
from documentor.ingest.loader import load_pages
from documentor.pipeline import answer

PROJECTION_CAP = 185_000   # stop after 3 fresh answers if the run would pass this many Groq tokens
OLD_LABEL = "old: dense retrieval · new: hybrid"


class ProjectionStop(RuntimeError):
    pass


def select_ids(value: str, lines: list[dict]) -> list[str]:
    """all, v1 (golden-v1), v2 (claude-drafted-v2) or a comma-separated id list."""
    ids = [line["id"] for line in lines]
    if value == "all":
        return ids
    if value in ("v1", "v2"):
        return [line["id"] for line in lines if (line.get("source") == V2_SOURCE) == (value == "v2")]
    chosen = {q.strip() for q in value.split(",") if q.strip()}
    if not chosen or chosen - set(ids):
        raise ValueError(f"unknown question ids: {sorted(chosen - set(ids)) or value!r}")
    return [q for q in ids if q in chosen]


def slices(lines: list[dict]) -> dict[str, list[str]]:
    by = lambda pred: [line["id"] for line in lines if pred(line)]
    return {"all": by(lambda q: True),
            "single-facet": by(lambda q: len(q["facets"]) == 1), "multi-facet": by(lambda q: len(q["facets"]) > 1),
            "identifier": by(is_identifier), "other": by(lambda q: not is_identifier(q)),
            "golden-v1": by(lambda q: q.get("source") != V2_SOURCE), "claude-drafted-v2": by(lambda q: q.get("source") == V2_SOURCE)}


def generate(items: list[dict], cfg: dict) -> tuple[dict, dict, dict]:
    """Answers with the production defaults. Stops after 3 fresh answers if the projection is over the cap."""
    llm = GroqLLM(cfg, sleep=budget_sleep(cfg["evaluation"]["budget_max_wait_s"]))
    answers, latencies = {}, {}
    used = {"fresh": 0, "fresh_tokens": 0, "cached": 0}
    for i, q in enumerate(items, 1):
        seen: list[int] = []

        def complete(messages, **overrides):
            out = llm.complete(messages, **overrides)
            seen.append(out.latency_ms)  # the model's own latency, kept by the cache so reruns match
            return out

        a = asdict(answer(q["question"], language="python", llm=SimpleNamespace(complete=complete)))
        answers[q["id"]], latencies[q["id"]] = a | {"question_id": q["id"]}, (seen[-1] if seen else None)
        tokens = (a["usage"] or {}).get("prompt_tokens", 0) + (a["usage"] or {}).get("completion_tokens", 0)
        if a["cache_hit"]:
            used["cached"] += 1
        elif a["usage"]:
            used["fresh"] += 1
            used["fresh_tokens"] += tokens
        status = "refused" if a["refused"] else f"cited {[s['n'] for s in a['sources']]}"
        print(f"  [{i}/{len(items)}] {q['id']:<6} {status}  {tokens:,} tokens{'  (cache)' if a['cache_hit'] else ''}",
              flush=True)
        if used["fresh"] == 3 and not used.get("projected"):
            used["projected"] = True
            per = used["fresh_tokens"] / 3
            projected = used["fresh_tokens"] + per * (len(items) - i)
            used["per_answer"], used["projected_total"] = round(per), round(projected)
            print(f"\nMeasured {per:,.0f} tokens per fresh answer; projected total {projected:,.0f} Groq tokens "
                  f"(cap {PROJECTION_CAP:,}).\n", flush=True)
            if projected > PROJECTION_CAP:
                raise ProjectionStop(f"Projected {projected:,.0f} tokens is over the {PROJECTION_CAP:,} cap; "
                                     "stopped after 3 answers, which are cached.")
    return answers, latencies, used


def old_vs_new(rows: dict, v1: list[str], new: dict, latencies: dict) -> dict:
    """The 30 golden-v1 questions against the Phase 3 run (eval/baselines/phase3.json)."""
    old = json.loads(resolve("eval/baselines/phase3.json").read_text())["summary"]["recursive"]
    old_cov = [float(q in old["cited_expected"]) for q in v1]
    new_cov = [float(rows[q]["cited_expected_section"]) for q in v1]
    old_ref = [float(q in old["false_refusals"]) for q in v1]
    new_ref = [float(rows[q]["refused"]) for q in v1]
    boot = lambda a, b: paired_bootstrap(a, b) | {"label": None}
    out = {"label": OLD_LABEL, "questions": len(v1),
           "old": {"citation_validity": old["citation_validity"], "section_coverage": old["citation_coverage"],
                   "cited_expected": len(old["cited_expected"]), "answered": len(v1) - len(old["false_refusals"]),
                   "false_refusals": old["false_refusals"], "tokens_per_answer": old["tokens_per_answer"],
                   "p50_generate_ms": old["p50_generate_ms"]},
           "new": {"citation_validity": new["citation_validity"], "section_coverage": new["section_coverage"],
                   "cited_expected": int(sum(new_cov)), "answered": new["answered"],
                   "false_refusals": list(new["false_refusals"]), "tokens_per_answer": new["tokens_per_answer"],
                   "p50_generate_ms": new["p50_generate_ms"]},
           "bootstrap": {"expected section cited (per question, refusal = 0)": boot(old_cov, new_cov),
                         "false refusal (per question)": boot(old_ref, new_ref)}}
    for b in out["bootstrap"].values():
        b["label"] = "clear" if b["clear"] else "within noise"
    return out


def faithfulness_summary(scores: dict[str, float | None], ids: list[str]) -> dict | None:
    values = {q: scores[q] for q in ids if scores.get(q) is not None}
    if not values:
        return None
    lowest = sorted(values.items(), key=lambda kv: kv[1])[:3]
    return {"scored": len(values), "mean": statistics.mean(values.values()),
            "perfect": sum(v == 1.0 for v in values.values()), "lowest": lowest}


def fmt(value, spec=".3f") -> str:
    return "–" if value is None else format(value, spec)


def render(run: dict) -> str:
    s, g, o = run["summary"], run["golden"], run["oos"]
    lines = [f"# Generator eval on golden set v2 — {run['timestamp']}", "",
             f"Answer model `{run['answer_model']}`, `{run['strategy']} · {run['mode']}`, k={run['k']}, context "
             f"≤ {run['context_max_tokens']:,} tokens, corpus {run['corpus_commit'][:7]}. {g['questions']} questions "
             f"({g['facets']} facets, {g['unverified']} unverified) and {o['total']} out-of-scope. Facet ratio {run['ratio']}.",
             f"Groq tokens this run: {run['tokens']['fresh_tokens']:,} over {run['tokens']['fresh']} fresh answers, "
             f"{run['tokens']['cached']} from cache.", ""]
    cols = list(s)
    table = [("Questions", "questions", "d"), ("Answered", "answered", "d"),
             ("Context evidence recall", "context_recall", ".3f"), ("Cited evidence recall", "cited_recall", ".3f"),
             ("Citation precision", "citation_precision", ".3f"), ("Citation validity", "citation_validity", ".3f"),
             ("Section citation coverage", "section_coverage", ".3f"),
             ("Ungrounded API rate (answered)", "ungrounded_rate", ".3f"),
             ("Ungrounded API rate (answers with code)", "ungrounded_rate_code", ".3f"),
             ("Prompt tokens", "prompt_tokens", ",.0f"), ("Completion tokens", "completion_tokens", ",.0f"),
             ("Reasoning tokens", "reasoning_tokens", ",.0f"), ("Tokens per answer", "tokens_per_answer", ","),
             ("p50 generate ms", "p50_generate_ms", ",.0f"), ("p95 generate ms", "p95_generate_ms", ",.0f")]
    lines += ["| Metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    lines += [f"| {label} | " + " | ".join(fmt(s[c].get(key), spec) for c in cols) + " |" for label, key, spec in table]
    lines += [f"| {o_} | " + " | ".join(str(s[c]["outcomes"][o_]) for c in cols) + " |" for o_ in OUTCOMES]
    fr = s["all"]["false_refusals"]
    lines += ["", f"Out-of-scope refused: {o['refused']} of {o['total']}"
              + (f" (answered: {', '.join(o['answered'])})" if o["answered"] else "") + ".",
              "False refusals: " + (", ".join(f"{q} ({c})" for q, c in fr.items()) or "none") + ".", ""]
    if run.get("faithfulness"):
        lines += ["## Faithfulness (RAGAS, judge `" + run["judge_model"] + "`, uncalibrated)", "",
                  "| Group | Scored | Mean | 1.0 scores | Lowest 3 |", "|---|---|---|---|---|"]
        for name, f in run["faithfulness"]["summary"].items():
            if f:
                low = ", ".join(f"{q} {v:.2f}" for q, v in f["lowest"])
                lines.append(f"| {name} | {f['scored']} | {f['mean']:.3f} | {f['perfect']} | {low} |")
        lines += ["", f"Phase 3 (dense retrieval, same judge, same 30 v1 questions): {run['phase3_faithfulness']:.3f}.", ""]
    ov = run["old_vs_new"]
    lines += [f"## Old vs new on the {ov['questions']} golden-v1 questions ({ov['label']})", "",
              "| Metric | Old | New |", "|---|---|---|",
              f"| Citation validity | {fmt(ov['old']['citation_validity'])} | {fmt(ov['new']['citation_validity'])} |",
              f"| Section citation coverage | {fmt(ov['old']['section_coverage'])} ({ov['old']['cited_expected']} of "
              f"{ov['old']['answered']}) | {fmt(ov['new']['section_coverage'])} ({ov['new']['cited_expected']} of "
              f"{ov['new']['answered']}) |",
              f"| False refusals | {', '.join(ov['old']['false_refusals']) or 'none'} | "
              f"{', '.join(ov['new']['false_refusals']) or 'none'} |",
              f"| Tokens per answer | {ov['old']['tokens_per_answer']:,} | {fmt(ov['new']['tokens_per_answer'], ',')} |",
              f"| p50 generate ms | {ov['old']['p50_generate_ms']:,} | {fmt(ov['new']['p50_generate_ms'], ',.0f')} |", "",
              "| Paired bootstrap (new − old) | Δ | 95% CI | |", "|---|---|---|---|"]
    lines += [f"| {name} | {b['diff']:+.3f} | [{b['lo']:+.3f}, {b['hi']:+.3f}] | {b['label']} |"
              for name, b in ov["bootstrap"].items()]
    ungrounded = [(q, r["ungrounded"]) for q, r in run["per_question"].items() if r["ungrounded"]]
    lines += ["", "## Ungrounded API names (check by hand)", ""]
    lines += [f"- {q}: {', '.join(f'`{n}`' for n in names)}" for q, names in ungrounded] or ["- none"]
    faith = run.get("faithfulness", {}).get("scores", {})
    lines += ["", "## Per question", "",
              "| id | facets | context recall | cited recall | citation precision | outcome | ungrounded | faithfulness |",
              "|---|---|---|---|---|---|---|---|"]
    for q, r in run["per_question"].items():
        lines.append(f"| {q} | {r['facets']} | {r['context_recall']:.2f} | {r['cited_recall']:.2f} | "
                     f"{fmt(r['citation_precision'], '.2f')} | {r['outcome']}{' (refused)' if r['refused'] else ''} | "
                     f"{', '.join(r['ungrounded'])} | {fmt(faith.get(q), '.2f')} |")
    return "\n".join(lines) + "\n"


def save(run: dict, json_path, md_path) -> None:
    json_path.write_text(json.dumps(run, indent=2))
    md_path.write_text(render(run), encoding="utf-8")
    baseline = {k: run[k] for k in ("timestamp", "corpus_commit", "answer_model", "strategy", "mode", "k", "ratio",
                                    "golden", "summary", "oos", "old_vs_new", "tokens")}
    if run.get("faithfulness"):
        baseline["faithfulness"] = run["faithfulness"]["summary"] | {"judge_model": run["judge_model"]}
    path = resolve("eval/baselines/generation_v2.json")
    path.write_text(json.dumps(baseline, indent=2) + "\n")


def day1(cfg: dict, golden_path) -> None:
    ev, r = cfg["evaluation"], cfg["retrieval"]
    pages = load_pages(cfg, ["python"], chunker.count_tokens, write=False)
    if warning := corpus_warning(json.loads(resolve(ev["retrieval_golden_meta"]).read_text())):
        print(warning)
    lines, questions, problems = load_golden_v2(golden_path, {p["slug"]: norm(p["text"]) for p in pages})
    if problems:
        sys.exit("Golden set problems:\n  " + "\n  ".join(problems))
    oos = load_jsonl(resolve(ev["oos_path"]))
    ratio = ev["chunking_eval"]["relevance_ratio"]
    ranges, unit_stats = unit_ranges(r["strategy"], cfg, pages)
    print(f"{len(lines)} golden + {len(oos)} out-of-scope questions; {r['strategy']} · {r['mode']}, k={r['top_k']}; "
          f"{unit_stats['units']} units, {unit_stats['unlocated']} unlocated.", flush=True)

    answers, latencies, used = generate(lines + oos, cfg)
    items, gold = {q["id"]: q for q in lines}, {q.qid: q for q in questions}
    rows = {q: score_answer(answers[q], items[q], gold[q], ranges, ratio) for q in items}
    groups = slices(lines)
    summary = {name: summarize(rows, ids, latencies) for name, ids in groups.items()}
    oos_ids = [q["id"] for q in oos]
    refused = [q for q in oos_ids if answers[q]["refused"]]
    run = {"timestamp": datetime.now().isoformat(timespec="seconds"),
           "corpus_commit": json.loads(resolve("data/raw/manifest.json").read_text())["commit"],
           "answer_model": cfg["llm"]["model"], "judge_model": None, "strategy": r["strategy"], "mode": r["mode"],
           "k": r["top_k"], "context_max_tokens": cfg["generation"]["context_max_tokens"], "ratio": ratio,
           "config": {k: cfg[k] for k in ("llm", "generation", "retrieval")},
           "golden": golden_stats(lines), "unit_stats": unit_stats, "slices": groups, "summary": summary,
           "oos": {"total": len(oos_ids), "refused": len(refused), "answered": [q for q in oos_ids if q not in refused]},
           "old_vs_new": old_vs_new(rows, groups["golden-v1"], summary["golden-v1"], latencies),
           "phase3_faithfulness": json.loads(resolve("eval/baselines/phase3.json").read_text())["summary"]["recursive"]["faithfulness"],
           "tokens": used | {"total_answers": len(answers)}, "per_question": rows, "latencies": latencies,
           "answers": answers}
    stamp = f"{datetime.now():%Y%m%d_%H%M}"
    json_path, md_path = resolve(f"eval/results/generation_{stamp}.json"), resolve(f"eval/results/generation_{stamp}.md")
    save(run, json_path, md_path)
    print(f"\nSaved {json_path}\nReport {md_path}\nBaseline eval/baselines/generation_v2.json\n")
    print(render(run).split("## Per question")[0])


def latest_results():
    found = sorted(resolve("eval/results").glob("generation_*.json"))
    if not found:
        sys.exit("No eval/results/generation_*.json yet; run Day 1 first.")
    return found[-1]


def day2(cfg: dict, ids_arg: str, results_path) -> None:
    """RAGAS faithfulness on the saved answers, added to the same results file."""
    from documentor.evaluation.ragas_eval import RagasScorer
    ev = cfg["evaluation"]
    json_path = results_path or latest_results()
    run = json.loads(json_path.read_text())
    md_path = json_path.with_suffix(".md")
    lines = load_jsonl(resolve(ev["retrieval_golden_path"]))
    ids = [q for q in select_ids(ids_arg, lines) if not run["answers"][q]["refused"]]
    items = {line["id"]: line for line in lines}
    scorer = RagasScorer(cfg, ev["judge_model"])
    root = resolve(ev["ragas_cache_path"])
    faith = run.setdefault("faithfulness", {"scores": {}, "errors": {}, "judge_tokens": 0})
    run["judge_model"] = ev["judge_model"]
    print(f"Faithfulness with {ev['judge_model']} on {len(ids)} answered questions from {json_path.name}", flush=True)
    try:
        for i, q in enumerate(ids, 1):
            a = run["answers"][q]
            sample = Sample(q, items[q]["question"], a["text"], [b["text"] for b in a["blocks"]], "")
            entry = score_sample(scorer, sample, ["faithfulness"], root)["faithfulness"]
            faith["scores"][q] = entry["value"]
            if entry["error"]:
                faith["errors"][q] = entry["error"]
            if not entry["cached"]:
                faith["judge_tokens"] += entry["tokens"]
            print(f"  [{i}/{len(ids)}] {q:<5} faithfulness={fmt(entry['value'], '.2f')}"
                  f"{'  (cache)' if entry['cached'] else ''}", flush=True)
    finally:
        groups = {name: run["slices"][name] for name in ("all", "golden-v1", "claude-drafted-v2")}
        faith["summary"] = {name: faithfulness_summary(faith["scores"], part) for name, part in groups.items()}
        save(run, json_path, md_path)
        print(f"\nUpdated {json_path} and {md_path}; judge tokens so far {faith['judge_tokens']:,}.")
    print(render(run).split("## Old vs new")[0])


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Generator eval on golden set v2.")
    ap.add_argument("--golden", default=cfg["evaluation"]["retrieval_golden_path"])
    ap.add_argument("--faithfulness", action="store_true", help="Day 2: score saved answers with RAGAS")
    ap.add_argument("--ids", default="all", help="with --faithfulness: all, v1, v2 or comma-separated ids")
    ap.add_argument("--results", help="with --faithfulness: results JSON (default: the newest)")
    args = ap.parse_args()
    if args.faithfulness:
        try:
            select_ids(args.ids, load_jsonl(resolve(cfg["evaluation"]["retrieval_golden_path"])))
        except ValueError as e:
            ap.error(str(e))
        day2(cfg, args.ids, resolve(args.results) if args.results else None)
    else:
        day1(cfg, resolve(args.golden))


if __name__ == "__main__":
    try:
        main()
    except ProjectionStop as e:
        print(e)
        sys.exit(2)
    except BudgetExhausted as e:
        print(budget_message(e))
        sys.exit(3)
    except Exception as e:
        if not is_daily_limit(str(e)):
            raise
        print(budget_message(BudgetExhausted(reset_hint(str(e)))))
        sys.exit(3)
