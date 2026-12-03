import argparse
import json
import sys
import time
from pathlib import Path

from analyze_router_v2 import RESULTS, SPLIT_FILE, TYPE, cost, mean, score, top_sim
from src.rag import _get_retriever

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"


def choose_bar():
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    dev = [q for q in split["dev"] if q in TYPE]
    off = sorted(top_sim(q) for q in dev if TYPE[q] == "off_topic")
    on = sorted(top_sim(q) for q in dev if TYPE[q] != "off_topic")
    return round((off[-1] + on[0]) / 2, 2)


def answer_row(cfg, base):
    """Measured eval row for the original question (off-topic has top-5 only)."""
    return RESULTS[cfg].get(base) or RESULTS[(cfg[0], 5)][base]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--router-k", type=int, choices=[5, 10], default=10)
    parser.add_argument("--cache-file", default="stream_v2_semantic_small_t0.95.jsonl")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    path = RESULTS_DIR / args.cache_file
    if not path.exists():
        raise SystemExit(f"Not found: {path}. Run run_semantic_v2.py first.")
    stream = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    bar = choose_bar()
    retriever = _get_retriever()
    retriever.retrieve("warm up", top_k=5)
    info = {}

    def retrieval(query):
        if query not in info:
            start = time.perf_counter()
            docs = retriever.retrieve(query, top_k=5)
            ms = (time.perf_counter() - start) * 1000
            info[query] = (max((d["similarity_score"] for d in docs), default=0.0), ms)
        return info[query]

    router_cfg = ("small", args.router_k)
    print(f"skip bar {bar:.2f} | router answers with small model at top-{args.router_k} | "
          f"{len(stream)} stream queries")

    def run(use_cache, use_router):
        cfg = router_cfg if use_router else ("large", 5)
        total_cost = total_ms = 0.0
        answered = skipped_count = false_hits = 0
        scores = []
        for r in stream:
            base = r["intent"].split("#")[0]
            is_near = "#nm" in r["intent"]
            sim, retr_ms = retrieval(r["query"])
            skipped = use_router and sim < bar
            a = answer_row(cfg, base)

            if skipped:
                q_score = 1.0 if TYPE[base] == "off_topic" else 0.0
            else:
                q_score = score(a)

            if use_cache and r["cache_hit"]:
                query_cost = 0.0
                query_ms = r["lookup_ms"]
                if r["false_hit"]:
                    false_hits += 1
                    q_score = 0.0
            else:
                lookup = r["lookup_ms"] if use_cache else 0.0
                if skipped:
                    query_cost, query_ms = 0.0, lookup + retr_ms
                    skipped_count += 1
                else:
                    query_cost, query_ms = cost(a), lookup + a["latency_ms"]
                    answered += 1
            total_cost += query_cost
            total_ms += query_ms
            if not is_near:
                scores.append(q_score)
        n = len(stream)
        return {
            "cost": total_cost / n, "ms": total_ms / n, "acc": mean(scores),
            "n_acc": len(scores), "false": false_hits, "answered": answered,
            "skipped": skipped_count,
        }

    systems = [
        ("baseline: always large, top-5, no cache", False, False),
        ("+ semantic cache only", True, False),
        (f"+ router only (skip, small, top-{args.router_k})", False, True),
        ("cache + router (the final system)", True, True),
    ]
    results = [(name, run(c, r)) for name, c, r in systems]
    base_cost = results[0][1]["cost"]
    base_ms = results[0][1]["ms"]

    print("\n---- final comparison on the test stream (400 queries) ----")
    print("system".ljust(46), "mean cost".rjust(11), "vs base".rjust(8), "mean ms".rjust(8),
          "vs base".rjust(8), "accuracy".rjust(9), "false hits".rjust(11), "LLM answers".rjust(12))
    for name, m in results:
        print(name.ljust(46), f"${m['cost']:.6f}".rjust(11),
              f"{1 - m['cost'] / base_cost:+.0%}".rjust(8), f"{m['ms']:.0f}".rjust(8),
              f"{1 - m['ms'] / base_ms:+.0%}".rjust(8), f"{m['acc']:.2f}".rjust(9),
              str(m["false"]).rjust(11), str(m["answered"]).rjust(12))
    print(f"\naccuracy proxy = graded verdict of each query's original question "
          f"({results[0][1]['n_acc']} queries; near-miss queries have no reference and are excluded)")
    print("queries skipped by the router (no LLM call, no cache hit):",
          {name.split(' (')[0][:24]: m["skipped"] for name, m in results if m["skipped"]})
    print("positive percentages mean cheaper or faster than the baseline")


if __name__ == "__main__":
    main()
