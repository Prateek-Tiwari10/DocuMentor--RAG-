"""Build-time check that the Docker image retrieves as well as the evaluated index. No LLM call.

It runs the 30 golden questions through the default search (recursive · hybrid, k=5) with the pinned
model and the exported index. Phase 4 measured R@5 0.93 (28 of 30) and MRR 0.780 with this setup, and
the Phase 5 Qdrant parity check reproduced them, so a lower score means the image is broken.
Run with: python -m documentor.api.selfcheck
"""
import sys
import time

from documentor.config import load_config, resolve
from documentor.evaluation import first_hit_rank, load_jsonl
from documentor.retrieval.dense import search

MIN_HITS = 28
MIN_MRR = 0.775


def main() -> int:
    cfg = load_config()
    golden = load_jsonl(resolve(cfg["evaluation"]["golden_path"]))
    start = time.perf_counter()
    ranks = {q["id"]: first_hit_rank(search(q["question"], language=q.get("language")), q) for q in golden}
    hits = sum(r is not None for r in ranks.values())
    mrr = sum(1 / r for r in ranks.values() if r) / len(ranks)
    missed = [qid for qid, r in ranks.items() if r is None]
    print(f"selfcheck: R@5 {hits}/{len(ranks)} ({hits / len(ranks):.2f}) · MRR {mrr:.3f} · missed {missed} · "
          f"{time.perf_counter() - start:.0f}s")
    if hits < MIN_HITS or mrr < MIN_MRR:
        print(f"selfcheck FAILED: expected at least {MIN_HITS} hits and MRR {MIN_MRR}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
