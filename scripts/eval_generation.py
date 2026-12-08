"""Generator eval on golden set v2 (60 Python questions) plus the 5 out-of-scope questions.

    python scripts/eval_generation.py --golden eval/golden_retrieval.jsonl     # generate answers (Groq)
    python scripts/eval_generation.py --judge --prompt-version v1 --smoke      # one answer, one metric
    python scripts/eval_generation.py --judge --prompt-version v1 --pilot      # 5 edge-case answers + checks
    python scripts/eval_generation.py --judge --prompt-version v1              # all answered in-scope answers

Answers are saved to eval/results/generation_<stamp>.json. The judge reads them and never regenerates them.
"""
import argparse
import csv
import json
import re
import statistics
import sys
from dataclasses import asdict
from datetime import datetime
from types import SimpleNamespace

from documentor.config import load_config, resolve
from documentor.evaluation import load_jsonl
from documentor.evaluation.judge import (METRICS, THRESHOLDS, CostLedger, CostStop, Judge, context_text,
                                         judgeable_ids, reliability)
from documentor.evaluation.ragas_eval import BudgetExhausted, budget_message, budget_sleep, is_daily_limit, reset_hint
from documentor.generation.cache import cache_key as llm_cache_key
from documentor.generation.citations import normalize_fences, split_fences
from documentor.generation.llm import GroqLLM
from documentor.generation.prompt import build_messages
from documentor.pipeline import answer

PROJECTION_CAP = 185_000   # Groq tokens; stop after 3 fresh answers if the run would pass this


class ProjectionStop(RuntimeError):
    pass


def generate(items: list[dict], cfg: dict, llm=None) -> tuple[dict, dict, dict]:
    """Answers with the production defaults. Stops after 3 fresh answers if the projection is over the cap."""
    llm = llm or GroqLLM(cfg, sleep=budget_sleep(cfg["evaluation"]["budget_max_wait_s"]))
    answers, latencies = {}, {}
    used = {"fresh": 0, "fresh_tokens": 0, "cached": 0}
    for i, q in enumerate(items, 1):
        seen: list[int] = []

        def complete(messages, **overrides):
            out = llm.complete(messages, **overrides)
            seen.append(out.latency_ms)  # the model's own latency, kept by the cache so reruns match
            return out

        a = asdict(answer(q["question"], language="python", llm=SimpleNamespace(complete=complete), cfg=cfg))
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
            print(f"\nMeasured {per:,.0f} tokens per fresh answer; projected total {projected:,.0f} Groq tokens "
                  f"(cap {PROJECTION_CAP:,}).\n", flush=True)
            if projected > PROJECTION_CAP:
                raise ProjectionStop(f"Projected {projected:,.0f} tokens is over the {PROJECTION_CAP:,} cap; "
                                     "stopped after 3 answers, which are cached.")
    return answers, latencies, used


def prompt_version_of(run: dict) -> str:
    return run.get("config", {}).get("generation", {}).get("prompt_version", "v1")


def load_answers(version: str, path=None) -> tuple:
    """The newest generation_*.json made with this prompt version (or the given file)."""
    paths = [resolve(path)] if path else sorted(resolve("eval/results").glob("generation_*.json"), reverse=True)
    for p in paths:
        run = json.loads(p.read_text())
        if "answers" in run and prompt_version_of(run) == version:
            return p, run
    sys.exit(f"No eval/results/generation_*.json with prompt_version {version}.")


def load_reference(cfg: dict, version: str) -> dict[str, dict]:
    path = resolve(cfg["evaluation"]["reference_grades"].format(version=version))
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def code_chars(text: str) -> int:
    return sum(len(seg) for seg, is_code in split_fences(normalize_fences(text)) if is_code)


COVERAGE_NOTE = re.compile(r"(docs?|documentation)\s+(do(es)?\s*n[o']t|does not|doesn't)\s+(cover|mention|say|describe|show)"
                           r"|not\s+(covered|mentioned|described|documented)\s+in|isn't\s+(covered|documented)", re.I)


def pick_pilot(answers: dict, ids: list[str]) -> dict[str, str]:
    """Five answers chosen to cover the edge cases, each id used once."""
    chosen: dict[str, str] = {}
    def take(reason, ranked):
        for q in ranked:
            if q not in chosen.values():
                chosen[reason] = q
                return
    text = lambda q: answers[q]["text"]
    take("longest answer", sorted(ids, key=lambda q: -len(text(q))))
    take("most code", sorted(ids, key=lambda q: -code_chars(text(q))))
    take("says part is not in the docs", [q for q in ids if COVERAGE_NOTE.search(text(q))])
    take("cites several blocks", sorted(ids, key=lambda q: -len(answers[q]["sources"])))
    take("prose only", [q for q in ids if code_chars(text(q)) == 0])
    return chosen


def context_matches_answer_model(cfg: dict, question: str, answer: dict) -> bool:
    """True if the judge's context rebuilds the exact messages the answer model was sent (an LLM cache hit)."""
    params = {"model": cfg["llm"]["model"], "temperature": cfg["llm"]["temperature"],
              "reasoning_effort": cfg["llm"]["reasoning_effort"],
              "max_completion_tokens": cfg["llm"]["max_completion_tokens"], "include_reasoning": False}
    messages = build_messages(question, context_text(answer), answer.get("language", "python"))
    key = llm_cache_key(params, messages)
    return (resolve(cfg["llm"]["cache_path"]) / key[:2] / f"{key}.json").exists()


def make_judge(cfg: dict, model: str | None = None) -> Judge:
    ev = cfg["evaluation"]
    model = model or ev["judge_model"]
    prices = ev["judge_price_per_1m"] if model == ev["judge_model"] else ev["judge_fallback_price_per_1m"]
    return Judge(cfg, model, prices, CostLedger(resolve(ev["judge_spend_path"]), ev["judge_max_cost_usd"]))


def judge_items(run: dict, ids: list[str]) -> list[tuple[str, str, dict]]:
    return [(q, run["answers"][q]["question"], run["answers"][q]) for q in ids]


def values(results: dict) -> dict[str, dict]:
    return {q: {m: row[m]["value"] for m in METRICS} for q, row in results.items()}


def four_metric_table(scores: dict[str, dict], rel: dict, judge_model: str) -> str:
    lines = [f"| Metric | Score | Answers scored | Judge vs reference (agreement, kappa) |", "|---|---|---|---|"]
    names = {"faithfulness": "Faithfulness", "answer_relevancy": "Answer relevance", "citation_support": "Citation support"}
    for m in METRICS:
        vals = [s[m] for s in scores.values() if s[m] is not None]
        mean = statistics.mean(vals) if vals else None
        r = rel.get(m)
        if r and r["agreement"] is not None:
            kappa = "undefined" if r["kappa"] is None else f"{r['kappa']:.2f}"
            agree = f"{r['agreement']:.0%}, κ {kappa}" + ("" if r["trusted"] else " — uncalibrated")
        else:
            agree = "—"
        lines.append(f"| {names[m]} | {'–' if mean is None else f'{mean:.3f}'} | {len(vals)} | {agree} |")
    trusted = sum(r["trusted"] for r in rel.values()) if rel else 0
    lines.append(f"| Judge reliability | trusted on {trusted} of 3 metrics | {max((r['n'] for r in rel.values()), default=0)} | — |")
    return "\n".join(lines) + f"\n\nJudge: `{judge_model}`; thresholds {THRESHOLDS}."


def judge_main(cfg: dict, args) -> None:
    ev = cfg["evaluation"]
    path, run = load_answers(args.prompt_version, args.answers)
    in_scope = run.get("in_scope") or [line["id"] for line in load_jsonl(resolve(ev["retrieval_golden_path"]))]
    ids = judgeable_ids(run["answers"], in_scope)
    if args.ids:
        wanted = {q.strip() for q in args.ids.split(",")}
        ids = [q for q in ids if q in wanted]
    print(f"Answers: {path.name} (prompt {args.prompt_version}); {len(ids)} answered in-scope questions to judge.")
    judge = make_judge(cfg, args.judge_model)
    print(f"Judge {judge.model}; phase spend so far ${judge.ledger.spent:.4f} of ${judge.ledger.cap_usd:.2f}.\n")

    if args.smoke:
        q = ids[0]
        res = judge.run(judge_items(run, [q])[:1], 1, on_first=1)
        e = res[q]["faithfulness"]
        print(f"\nSmoke test {q} faithfulness={e['value']} cost ${e['usd']:.5f} (all three metrics ran: "
              f"${sum(x['usd'] for x in res[q].values()):.5f}).")
        return

    reference = load_reference(cfg, args.prompt_version)
    if args.pilot:
        pilot = pick_pilot(run["answers"], ids)
        for reason, q in pilot.items():
            print(f"  pilot {q:<5} {reason}{'  (graded by Claude)' if q in reference else ''}")
        res = judge.run(judge_items(run, list(pilot.values())), ev["judge_concurrency"], on_first=len(pilot))
        pilot_report(cfg, run, ids, pilot, res, reference, judge)
        return

    res = judge.run(judge_items(run, ids), ev["judge_concurrency"])
    scores = values(res)
    rel = reliability({q: r for q, r in reference.items() if q in scores}, scores) if reference else {}
    out = {"timestamp": datetime.now().isoformat(timespec="seconds"), "prompt_version": args.prompt_version,
           "answers_file": path.name, "judge_model": judge.model, "ragas_version": judge.version,
           "judge_settings": {"temperature": "omitted (model accepts only the default, 1)",
                              "max_completion_tokens": ev["judge_max_tokens"],
                              "citation_max_completion_tokens": ev["judge_citation_max_tokens"]},
           "thresholds": THRESHOLDS, "ids": ids, "scores": scores, "reliability": rel,
           "details": {q: {m: {k: v for k, v in e.items() if k != "attempts"} for m, e in row.items()}
                       for q, row in res.items()},
           "run_usd": sum(e["usd"] for row in res.values() for e in row.values() if not e["cached"]),
           "phase_usd": judge.ledger.spent}
    out_path = resolve(f"eval/results/judge_{args.prompt_version}_{judge.model}_{datetime.now():%Y%m%d_%H%M}.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}\n")
    print(four_metric_table(scores, rel, judge.model))
    for m, r in rel.items():
        print(f"  {m}: n={r['n']} table={r['table']} {r['note']} disagreements={r['disagreements']}")
    print(f"\nThis run ${out['run_usd']:.4f}; phase total ${judge.ledger.spent:.4f} of ${judge.ledger.cap_usd:.2f}.")


def pilot_report(cfg, run, ids, pilot, res, reference, judge) -> None:
    ev = cfg["evaluation"]
    answers = run["answers"]
    checks = {}
    same = {q: context_matches_answer_model(cfg, answers[q]["question"], answers[q]) for q in pilot.values()}
    truncated = {q: sum(b.get("truncated", False) for b in answers[q]["blocks"]) for q in pilot.values()}
    checks[1] = (all(same.values()), f"rebuilt context hits the answer model's cache for {sum(same.values())}/{len(same)}; "
                 f"truncated blocks kept: {truncated}")
    bad = [q for q in ids if answers[q]["refused"] or q not in (run.get("in_scope") or ids)]
    checks[2] = (not bad, f"{len(ids)} judged, {len(answers) - len(ids)} refused or out-of-scope left out")
    final = [a for row in res.values() for e in row.values() for a in e.get("attempts", [])[-1:]]
    cut = sum(a["length_cutoffs"] for a in final)
    retried = sum(len(e.get("attempts", [])) > 1 for row in res.values() for e in row.values())
    checks[3] = (cut == 0, f"{cut} replies cut off after retries; {retried} metric calls needed a retry")
    invalid = sum(row["citation_support"].get("invalid_json", 0) for row in res.values())
    nulls = [q for q, row in res.items() if row["citation_support"]["value"] is None]
    checks[4] = (invalid == 0, f"{invalid} invalid JSON replies; citation score None for {nulls}")
    print("\n=== Citation statements (checks 5 and 6)")
    for reason, q in pilot.items():
        print(f"--- {q} ({reason})")
        for s in res[q]["citation_support"].get("statements") or []:
            t = " ".join(str(s.get("text", "")).split())
            print(f"   need={s.get('needs_citation')!s:5} cited={s.get('cited')} supported={s.get('supported')!s:5} | {t[:150]}")
    print("\n=== Answer relevance generated questions (check 7)")
    for reason, q in pilot.items():
        e = res[q]["answer_relevancy"]
        outs = [o for a in e.get("attempts", []) for o in a.get("outputs", [])]
        print(f"--- {q} score={e['value']} question: {answers[q]['question'][:90]}")
        for o in outs:
            print(f"   {str(o)[:220]}")
    again = judge.run(judge_items(run, list(pilot.values())), ev["judge_concurrency"], on_first=5, report=lambda *_: None)
    all_cached = all(e["cached"] for row in again.values() for e in row.values())
    checks[8] = (all_cached, f"temperature omitted (gpt-6 accepts only 1; RAGAS sends 1.0), "
                 f"max_completion_tokens {ev['judge_max_tokens']} / {ev['judge_citation_max_tokens']}; "
                 f"rerun served from cache: {all_cached}")
    stored = [sum(e["usd"] for e in row.values()) for row in res.values()]  # cost recorded with each cache entry
    per = statistics.mean(stored) if stored else 0.0
    projected = judge.ledger.spent + per * 2 * len(ids)
    checks[9] = (projected <= judge.ledger.cap_usd,
                 f"${per:.4f} per answer; v1 + v2 ({2 * len(ids)} answers) projected to ${projected:.3f} phase total "
                 f"(cap ${judge.ledger.cap_usd:.2f})")
    print("\n=== Pilot vs Claude reference grades")
    for q in pilot.values():
        if q in reference:
            j = {m: res[q][m]["value"] for m in METRICS}
            print(f"   {q}: judge {j} | reference supported={reference[q]['supported']} relevant={reference[q]['relevant']} "
                  f"citations_ok={reference[q]['citations_ok']} | note: {reference[q]['note'][:160]}")
    print("\n=== Checks (5, 6 and 7 are read from the lists above)")
    for n in sorted(checks):
        ok, detail = checks[n]
        print(f"  {n}. {'PASS' if ok else 'FAIL'}  {detail}")


def main() -> None:
    cfg = load_config()
    ev = cfg["evaluation"]
    ap = argparse.ArgumentParser(description="Generate answers, or judge saved answers, for the generator eval.")
    ap.add_argument("--golden", default=ev["retrieval_golden_path"])
    ap.add_argument("--judge", action="store_true", help="score saved answers; never calls the answer model")
    ap.add_argument("--prompt-version", default="v1")
    ap.add_argument("--answers", help="with --judge: a generation_*.json (default: newest for the prompt version)")
    ap.add_argument("--ids", help="with --judge: comma-separated ids")
    ap.add_argument("--judge-model", help="with --judge: override the judge model (the fallback)")
    ap.add_argument("--smoke", action="store_true", help="with --judge: one answer")
    ap.add_argument("--pilot", action="store_true", help="with --judge: 5 edge-case answers and the 9 checks")
    args = ap.parse_args()
    if args.judge:
        judge_main(cfg, args)
        return
    lines, oos = load_jsonl(resolve(args.golden)), load_jsonl(resolve(ev["oos_path"]))
    print(f"{len(lines)} golden + {len(oos)} out-of-scope questions", flush=True)
    answers, latencies, used = generate(lines + oos, cfg)
    run = {"timestamp": datetime.now().isoformat(timespec="seconds"),
           "corpus_commit": json.loads(resolve("data/raw/manifest.json").read_text())["commit"],
           "answer_model": cfg["llm"]["model"], "config": {k: cfg[k] for k in ("llm", "generation", "retrieval")},
           "in_scope": [q["id"] for q in lines], "oos": [q["id"] for q in oos],
           "tokens": used, "latencies": latencies, "answers": answers}
    path = resolve(f"eval/results/generation_{datetime.now():%Y%m%d_%H%M}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, indent=2))
    print(f"\nSaved {path}: {len(answers)} answers, {used['fresh_tokens']:,} Groq tokens over {used['fresh']} fresh.")


if __name__ == "__main__":
    try:
        main()
    except CostStop as e:
        print(e)
        sys.exit(4)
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
