"""Generator eval: generate answers for golden set v2 (60 Python questions) plus the 5 out-of-scope questions.

    python scripts/eval_generation.py --golden eval/golden_retrieval.jsonl

The answers are saved to eval/results/generation_<stamp>.json for the judge, which never regenerates them.
"""
import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from types import SimpleNamespace

from documentor.config import load_config, resolve
from documentor.evaluation import load_jsonl
from documentor.evaluation.ragas_eval import BudgetExhausted, budget_message, budget_sleep, is_daily_limit, reset_hint
from documentor.generation.llm import GroqLLM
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


def main() -> None:
    cfg = load_config()
    ev = cfg["evaluation"]
    ap = argparse.ArgumentParser(description="Generate answers for the generator eval.")
    ap.add_argument("--golden", default=ev["retrieval_golden_path"])
    args = ap.parse_args()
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
