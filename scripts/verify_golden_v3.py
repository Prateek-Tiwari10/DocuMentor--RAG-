"""Second-model check of eval/golden_v3/master.jsonl. The checker is Qwen on Groq: not the model that wrote the items
(Claude), and not the model under test (gpt-oss-120b). It only raises flags; a reviewer decides each one.

- support: does the evidence alone state each claim, and do the claims answer the whole question?
- extra: does each further passage accepted as evidence for a facet really help to answer the question?
- refusal: does any of the best keyword hits answer a question marked unanswerable?

Replies are cached, so a rerun only pays for items whose text changed.

python scripts/verify_golden_v3.py            # check, print the flags that nobody has decided yet
python scripts/verify_golden_v3.py --report   # the same from the cache, no calls
python scripts/verify_golden_v3.py --promote  # mark items as verified; an item with an open flag or no check stays out

A flag is closed by changing the item, or by a line in flag_decisions.jsonl that says why the item is right as it is.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

sys.path.insert(0, str(Path(__file__).parent))
from build_golden_v3 import DIR, load_corpus  # noqa: E402

from documentor.config import load_config, resolve  # noqa: E402
from documentor.evaluation import golden_v3 as g  # noqa: E402
from documentor.evaluation import load_jsonl  # noqa: E402

MODEL = "qwen/qwen3.8-27b"
BASE_URL = "https://api.groq.com/openai/v1"
BATCH_CHARS = 14000       # about 4,000 tokens; the free tier allows 8,000 a minute and 100 requests a day
MAX_OUTPUT = 480          # the free tier allows 1,000 output tokens a minute, so replies must be short
BATCH_VERDICTS = 18       # claims or passages per request, so that the reply fits in MAX_OUTPUT

SUPPORT = """You audit test items for a documentation assistant. Judge each item only from its own evidence, never from your own knowledge.
For each claim: "supported" is true if the evidence states it or directly shows it in code. Different example values are fine when the API is used the same way. If any part of the claim is missing from the evidence, it is false.
For each item: "complete" is true if its claims together answer every part of the question.
Be strict: finding a wrong item is the goal.
Return compact JSON only, without line breaks. "why" gives a reason of at most 15 words for every false, and is left out when all are true:
{"items": [{"id": "q00", "supported": {"c1": true, "c2": false}, "complete": true, "why": {"c2": "..."}}]}

"""
EXTRA = """Each item is one part of a question about a software library, the expected answer to that part, and passages P1, P2, ... from the documentation.
Judge each passage on its own. A passage "helps" (true) if a reader who sees only that passage gets the main point of the expected answer, stated or shown in code. Different example values are fine, and minor details may be missing. It is false if the passage is only about the same topic or needs another passage to make the point.
Return compact JSON only, without line breaks. "why" gives a reason of at most 15 words for every false, and is left out when all are true:
{"items": [{"id": "q00.f1", "helps": {"P1": true, "P2": false}, "why": {"P2": "..."}}]}

"""
REFUSAL = """Each question below is meant to be unanswerable from the documentation. Check the passages listed with it.
"answerable" is true only if a passage really gives the answer, or a substantial part of it, to that exact question.
Return compact JSON only, without line breaks: {"items": [{"id": "u00", "answerable": false, "why": "at most 15 words"}]}

"""


def support_text(item: dict, corpus: dict) -> str:
    claims = "\n".join(f"{c['claim_id'].split('.')[1]}: {c['text']}" for c in item["claims"])
    evidence = "\n---\n".join(f["any_of"][0]["quote"] for f in item["facets"])
    return f"=== ITEM {item['id']} ({item['language']})\nQuestion: {item['question']}\nClaims:\n{claims}\nEvidence:\n{evidence}\n"


def extra_text(facet: dict, item: dict) -> str:
    claims = "\n".join(c["text"] for c in item["claims"] if c["facet_id"] == facet["facet_id"])
    claims += "".join(f"\nAlso a full answer: {a}" for a in item["also_accept"])
    passages = "\n".join(f"P{n}: {a['quote']}" for n, a in enumerate(facet["any_of"][1:], 1))
    return f"=== ITEM {facet['facet_id']} ({item['language']})\nQuestion: {item['question']}\nExpected:\n{claims}\nPassages:\n{passages}\n"


def refusal_text(item: dict, corpus: dict) -> str:
    c = corpus[item["language"]]
    hits = [c["chunks"][cid] for cid, _ in c["index"].top_n(item["question"], 4)]
    passages = "\n---\n".join(f"{h['heading_path']}\n{h['text'][:1100]}" for h in hits)
    return f"=== ITEM {item['id']} ({item['language']})\nQuestion: {item['question']}\nPassages:\n{passages}\n"


def batches(texts: list[tuple[str, str, int]]) -> list[list[tuple[str, str]]]:
    """Group (id, text, number of verdicts) by the size of the question and of the expected reply."""
    out, size, verdicts = [[]], 0, 0
    for key, text, n in texts:
        if out[-1] and (size + len(text) > BATCH_CHARS or verdicts + n > BATCH_VERDICTS):
            out.append([])
            size = verdicts = 0
        out[-1].append((key, text))
        size += len(text)
        verdicts += n
    return [b for b in out if b]


class Checker:
    def __init__(self):
        self.client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=BASE_URL, timeout=90, max_retries=0)
        self.cache = resolve("data/cache/golden_v3")
        self.cache.mkdir(parents=True, exist_ok=True)
        self.tokens = 0

    def path(self, prompt: str, text: str) -> Path:
        return self.cache / f"{hashlib.sha256((MODEL + prompt + text).encode()).hexdigest()}.json"

    def ask(self, prompt: str, batch: list[tuple[str, str]]) -> None:
        text = prompt + "\n".join(t for _, t in batch)
        errors = 0
        while errors < 2:
            try:
                out = self.client.chat.completions.create(
                    model=MODEL, messages=[{"role": "user", "content": text}], temperature=0, reasoning_effort="none",
                    max_completion_tokens=MAX_OUTPUT, response_format={"type": "json_object"})
            except RateLimitError as e:  # the reply says how long to wait
                if "too large" in str(e):
                    print(f"  skipped {[i for i, _ in batch]}: {str(e)[:300]}", flush=True)
                    return
                wait = float(e.response.headers.get("retry-after") or 20)
                if wait > 180:
                    sys.exit(f"Daily Groq limit reached; rerun in {wait / 60:.0f} minutes. Finished items are cached.")
                time.sleep(wait + 0.5)
                continue
            except Exception as e:  # noqa: BLE001 - e.g. invalid JSON from the model: try once more
                errors += 1
                print(f"  retry {[i for i, _ in batch]}: {str(e)[:120]}", flush=True)
                continue
            self.tokens += out.usage.total_tokens
            found = {r.get("id"): r for r in json.loads(out.choices[0].message.content).get("items", [])}
            for qid, body in batch:
                if qid in found:
                    self.path(prompt, body).write_text(json.dumps(found[qid]))
            return


def check(items: list[dict], corpus: dict, checker: Checker, ask: bool) -> tuple[list[dict], set[str]]:
    """(flags, ids of items with a missing reply). Each flag names the claim, passage or item it is about."""
    answer = [i for i in items if g.answerable(i)]
    jobs = [(SUPPORT, [(i["id"], support_text(i, corpus), i) for i in answer]),
            (EXTRA, [(f["facet_id"], extra_text(f, i), i) for i in answer for f in i["facets"] if len(f["any_of"]) > 1]),
            (REFUSAL, [(i["id"], refusal_text(i, corpus), i) for i in items if not g.answerable(i)])]
    flags, unchecked = [], set()
    for prompt, texts in jobs:
        for _ in range(2 if ask else 0):  # a second round picks up what the model skipped
            todo = batches([(key, t, verdicts(prompt, key, i)) for key, t, i in texts
                            if not checker.path(prompt, t).exists()])
            for n, batch in enumerate(todo, 1):
                checker.ask(prompt, batch)
                print(f"  {time.strftime('%H:%M:%S')} batch {n}/{len(todo)}: {', '.join(k for k, _ in batch)}", flush=True)
        for key, text, item in texts:
            path = checker.path(prompt, text)
            reply = json.loads(path.read_text()) if path.exists() else None
            if reply is None:
                unchecked.add(item["id"])
            else:
                flags += [{"item": item["id"], "flag": f, "kind": k, "reason": r, "text": t}
                          for f, k, r, t in read_reply(prompt, reply, key, item)]
    return flags, unchecked


def verdicts(prompt: str, key: str, item: dict) -> int:
    if prompt is EXTRA:
        return next(len(f["any_of"]) - 1 for f in item["facets"] if f["facet_id"] == key)
    return len(item["claims"]) + 1 if prompt is SUPPORT else 1


def read_reply(prompt: str, reply: dict, key: str, item: dict) -> list[tuple]:
    """(flag id, kind, reason, text) for everything the checker objects to or left out."""
    if prompt is REFUSAL:
        return [] if reply.get("answerable") is False else [(key, "answerable", reply.get("why"), item["question"])]
    why = reply.get("why") if isinstance(reply.get("why"), dict) else {}
    said = reply.get("helps" if prompt is EXTRA else "supported") or {}
    if prompt is EXTRA:
        facet = next(f for f in item["facets"] if f["facet_id"] == key)
        parts = [(f"P{n}", f"{key}.{passage_key(a)}", "weak passage",
                  f"{a['slug']} | {a['section']} | {' '.join(a['quote'].split())[:160]}")
                 for n, a in enumerate(facet["any_of"][1:], 1)]
    else:
        parts = [(c["claim_id"].split(".")[1], c["claim_id"], "unsupported", c["text"]) for c in item["claims"]]
        parts.append(("complete", key, "incomplete", item["question"]))
        said = said | {"complete": reply.get("complete")}
    return [(flag, kind, why.get(short) or ("no reason given" if short in said else "not judged"), text)
            for short, flag, kind, text in parts if said.get(short) is not True]


def passage_key(alt: dict) -> str:
    return hashlib.sha256((alt["slug"] + " ".join(alt["quote"].split())).encode()).hexdigest()[:6]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", help="comma-separated item ids; default: every item that is not rejected")
    parser.add_argument("--report", action="store_true", help="use cached replies only, make no calls")
    parser.add_argument("--promote", action="store_true", help="update the status of every item in master.jsonl")
    args = parser.parse_args()
    load_dotenv(resolve(".env"))
    master = resolve(DIR) / "master.jsonl"
    everything = load_jsonl(master)
    items = [i for i in everything if i["status"] != "rejected"
             and (args.promote or not args.ids or i["id"] in args.ids.split(","))]
    checker = Checker()
    flags, unchecked = check(items, load_corpus(load_config()), checker, ask=not (args.report or args.promote))
    decided_path = resolve(DIR) / "flag_decisions.jsonl"
    decided = {d["flag"]: d["reason"] for d in (load_jsonl(decided_path) if decided_path.exists() else [])}
    open_flags = [f for f in flags if f["flag"] not in decided]
    for f in open_flags:
        print(f"{f['flag']} {f['kind'].upper()}: {f['reason']}\n      > {f['text']}")
    print(f"\n{MODEL}: {len(items) - len(unchecked)} of {len(items)} items checked, {len(flags)} flags on "
          f"{len({f['item'] for f in flags})} items, {len(open_flags)} still open, {checker.tokens:,} tokens used"
          + (f"; NOT CHECKED: {', '.join(sorted(unchecked))}" if unchecked else ""))
    if args.promote:
        blocked = unchecked | {f["item"] for f in open_flags}
        for i in items:
            i["status"] = "reviewed" if i["id"] in blocked else "verified"
            i["review"]["second_check"] = None if i["id"] in unchecked else {
                "model": MODEL, "flags": [{"flag": f["flag"], "kind": f["kind"], "decision": decided.get(f["flag"])}
                                          for f in flags if f["item"] == i["id"]]}
        master.write_text(g.dump_jsonl(everything), encoding="utf-8")
        print(f"{len(items) - len(blocked)} items verified, {len(blocked)} held back: {', '.join(sorted(blocked))}")


if __name__ == "__main__":
    main()
