import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from run_stream import load_memo, make_answer_fn, mean
from src.cache import normalize_query
from src.cached_rag import cached_answer, make_cache
from src.llm import LARGE_MODEL, SMALL_MODEL

PROJECT_ROOT = Path(__file__).resolve().parent
STREAM_FILE = PROJECT_ROOT / "data" / "eval" / "stream_v2.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["large", "small"], default="small")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if not STREAM_FILE.exists():
        raise SystemExit(f"Not found: {STREAM_FILE}. Run build_stream_v2.py first.")
    stream = [json.loads(l) for l in STREAM_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]

    model = LARGE_MODEL if args.model == "large" else SMALL_MODEL
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    memo, memo_path = load_memo(args.model)
    counters = {"from_memo": 0, "live_calls": 0}
    answer_fn = make_answer_fn(memo, memo_path, counters)
    cache = make_cache(max_entries=10000)
    print(f"model: {model} | stream: {len(stream)} queries | answers already measured: {len(memo)}")

    first_intent = {}
    seen_intents = set()
    rows = []
    for item in stream:
        key = normalize_query(item["query"])
        first_intent.setdefault(key, item["intent"])

        r = cached_answer(item["query"], cache, model=model, log=False, answer_fn=answer_fn)

        matched_intent = None
        false_hit = False
        if r["cache_hit"]:
            matched_intent = first_intent.get(normalize_query(r.get("matched_query") or ""))
            false_hit = matched_intent is not None and matched_intent != item["intent"]

        repeat_intent = item["intent"] in seen_intents
        seen_intents.add(item["intent"])

        rows.append({
            "i": item["i"],
            "base_id": item["base_id"],
            "intent": item["intent"],
            "variant": item["variant"],
            "query": item["query"],
            "status": r["status"],
            "cache_hit": r["cache_hit"],
            "matched_intent": matched_intent,
            "false_hit": false_hit,
            "repeat_intent": repeat_intent,
            "cost_usd": r["cost_usd"],
            "saved_cost_usd": r["saved_cost_usd"],
            "latency_ms": r["latency_ms"],
            "saved_latency_ms": r["saved_latency_ms"],
        })
        if (item["i"] + 1) % 50 == 0:
            print(f"  {item['i'] + 1}/{len(stream)} queries done "
                  f"(live LLM calls so far: {counters['live_calls']})")

    out_path = RESULTS_DIR / f"stream_v2_exact_{args.model}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n = len(rows)
    hits = [r for r in rows if r["cache_hit"]]
    false_hits = [r for r in hits if r["false_hit"]]
    repeats = [r for r in rows if r["repeat_intent"]]
    captured = [r for r in repeats if r["cache_hit"] and not r["false_hit"]]
    missed = [r for r in repeats if not r["cache_hit"]]

    actual_cost = sum(r["cost_usd"] for r in rows)
    saved_cost = sum(r["saved_cost_usd"] for r in rows)
    nocache_cost = actual_cost + saved_cost

    print("\n---- summary: exact-match cache on stream v2 ----")
    print("model                 :", model)
    print("queries               :", n, f"({len(seen_intents)} distinct intents)")
    print(f"hits                  : {len(hits)}  (hit rate {len(hits) / n:.2f})")
    print(f"false hits            : {len(false_hits)}  (wrong answer served; should be 0)")
    for start in range(0, n, 100):
        chunk = rows[start:start + 100]
        rate = sum(1 for r in chunk if r["cache_hit"]) / len(chunk)
        print(f"  queries {start + 1}-{start + len(chunk)}: hit rate {rate:.2f}")

    print("by wording:")
    for variant in ("original", "noisy", "paraphrase", "near_miss"):
        group = [r for r in rows if r["variant"] == variant]
        if group:
            h = sum(1 for r in group if r["cache_hit"])
            print(f"  {variant.ljust(10)} {len(group):4d} queries, {h:4d} hits ({h / len(group):.2f})")

    print(f"asked before (same intent, any wording): {len(repeats)} queries")
    print(f"  caught by exact cache   : {len(captured)}")
    print(f"  MISSED opportunities    : {len(missed)}", dict(Counter(r["variant"] for r in missed)))
    print(f"  cost of missed ones     : ${sum(r['cost_usd'] for r in missed):.6f}")
    print(f"  best possible hit rate  : {len(repeats) / n:.2f}  (a perfect cache with no false hits)")

    print(f"cost without cache    : ${nocache_cost:.6f}")
    print(f"cost with cache       : ${actual_cost:.6f}")
    if nocache_cost:
        print(f"saved                 : ${saved_cost:.6f}  ({saved_cost / nocache_cost:.0%})")
    print(f"mean latency, no cache: {mean(r['latency_ms'] + r['saved_latency_ms'] for r in rows):.0f} ms")
    print(f"mean latency, cache   : {mean(r['latency_ms'] for r in rows):.0f} ms")
    print("answers reused from earlier measurements:", counters["from_memo"])
    print("new live LLM calls in this run          :", counters["live_calls"])
    print("results file          :", out_path)


if __name__ == "__main__":
    main()
