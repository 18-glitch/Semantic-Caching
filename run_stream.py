import argparse
import copy
import json
import random
import sys
from pathlib import Path

from src.cache import normalize_query
from src.cached_rag import cached_answer, make_cache
from src.llm import LARGE_MODEL, SMALL_MODEL
from src.rag import answer

PROJECT_ROOT = Path(__file__).resolve().parent
EVAL_SET = PROJECT_ROOT / "data" / "eval" / "eval_set.jsonl"
STREAM_FILE = PROJECT_ROOT / "data" / "eval" / "stream.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 7
STREAM_LENGTH = 300
ZIPF_S = 1.0
P_ORIGINAL = 0.55   # original wording
P_NOISY = 0.20      # same words, different case / spacing / punctuation
# the remaining 25% use the reviewed paraphrase

RECORD_FIELDS = (
    "answer", "status", "error", "retrieved_ids", "retrieval_scores", "sources",
    "model", "input_tokens", "output_tokens", "cost_usd",
    "retrieval_ms", "generation_ms", "latency_ms", "retries",
)


def load_items():
    if not EVAL_SET.exists():
        raise SystemExit(f"Not found: {EVAL_SET}. Run build_eval_set.py first.")
    items = []
    for line in EVAL_SET.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    if len(items) < 2:
        raise SystemExit("Need at least 2 questions in the eval set.")
    return items


def noisy(query, rng):
    choice = rng.choice(("lower", "upper", "spaces", "no_punct", "extra_punct"))
    if choice == "lower":
        return query.lower()
    if choice == "upper":
        return query.upper()
    if choice == "spaces":
        return "  ".join(query.split(" "))
    if choice == "no_punct":
        return query.rstrip("?.! ")
    return query.rstrip("?.! ") + "??"


def build_stream(items, rng):
    order = items[:]
    rng.shuffle(order)
    weights = [1.0 / (rank + 1) ** ZIPF_S for rank in range(len(order))]
    picks = rng.choices(order, weights=weights, k=STREAM_LENGTH)

    stream = []
    for i, item in enumerate(picks):
        r = rng.random()
        if r < P_ORIGINAL:
            variant, query = "original", item["question"]
        elif r < P_ORIGINAL + P_NOISY:
            variant, query = "noisy", noisy(item["question"], rng)
        elif item.get("paraphrase"):
            variant, query = "paraphrase", item["paraphrase"]
        else:
            variant, query = "original", item["question"]
        stream.append({"i": i, "base_id": item["id"], "variant": variant, "query": query})
    return stream


def get_stream():
    if STREAM_FILE.exists():
        stream = [json.loads(l) for l in STREAM_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"loaded existing stream: {len(stream)} queries (delete {STREAM_FILE.name} to rebuild)")
        return stream
    stream = build_stream(load_items(), random.Random(SEED))
    with open(STREAM_FILE, "w", encoding="utf-8") as f:
        for row in stream:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"built new stream: {len(stream)} queries, saved to {STREAM_FILE.name}")
    return stream


def load_memo(model_key):
    """Answers measured earlier: baseline eval runs plus anything fetched by this script."""
    memo = {}
    eval_path = RESULTS_DIR / f"eval_{model_key}.jsonl"
    if eval_path.exists():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") == "ok" and (row.get("answer") or "").strip():
                record = {k: row[k] for k in RECORD_FIELDS if k in row}
                record["query"] = row["question"]
                memo[normalize_query(row["question"])] = record

    memo_path = RESULTS_DIR / f"memo_{model_key}.jsonl"
    if memo_path.exists():
        for line in memo_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                memo[row["key"]] = row["record"]
    return memo, memo_path


def make_answer_fn(memo, memo_path, counters):
    def fn(query, model, top_k, log=False):
        key = normalize_query(query)
        if key in memo:
            counters["from_memo"] += 1
            record = copy.deepcopy(memo[key])
            record["query"] = query
            return record

        counters["live_calls"] += 1
        record = answer(query, model=model, top_k=top_k, log=False)
        if record["status"] == "ok" and (record["answer"] or "").strip():
            memo[key] = copy.deepcopy(record)
            with open(memo_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "record": record}, ensure_ascii=False) + "\n")
        return record
    return fn


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["large", "small"], default="small")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    model = LARGE_MODEL if args.model == "large" else SMALL_MODEL
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    stream = get_stream()
    memo, memo_path = load_memo(args.model)
    counters = {"from_memo": 0, "live_calls": 0}
    answer_fn = make_answer_fn(memo, memo_path, counters)
    cache = make_cache(max_entries=10000)
    print(f"model: {model} | answers already measured: {len(memo)}")

    seen_intents = set()
    rows = []
    for item in stream:
        r = cached_answer(item["query"], cache, model=model, log=False, answer_fn=answer_fn)
        repeat_intent = item["base_id"] in seen_intents
        seen_intents.add(item["base_id"])
        rows.append({
            "i": item["i"],
            "base_id": item["base_id"],
            "variant": item["variant"],
            "query": item["query"],
            "status": r["status"],
            "cache_hit": r["cache_hit"],
            "repeat_intent": repeat_intent,
            "cost_usd": r["cost_usd"],
            "saved_cost_usd": r["saved_cost_usd"],
            "latency_ms": r["latency_ms"],
            "saved_latency_ms": r["saved_latency_ms"],
        })
        if (item["i"] + 1) % 25 == 0:
            print(f"  {item['i'] + 1}/{len(stream)} queries done "
                  f"(live LLM calls so far: {counters['live_calls']})")

    out_path = RESULTS_DIR / f"stream_exact_{args.model}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n = len(rows)
    hits = sum(1 for r in rows if r["cache_hit"])
    repeats = [r for r in rows if r["repeat_intent"]]
    captured = [r for r in repeats if r["cache_hit"]]
    missed = [r for r in repeats if not r["cache_hit"]]

    actual_cost = sum(r["cost_usd"] for r in rows)
    saved_cost = sum(r["saved_cost_usd"] for r in rows)
    nocache_cost = actual_cost + saved_cost

    print("\n---- summary: exact-match cache ----")
    print("model                 :", model)
    print("queries               :", n, f"({len(seen_intents)} distinct questions)")
    print(f"hits                  : {hits}  (hit rate {hits / n:.2f})")
    for start in range(0, n, 100):
        chunk = rows[start:start + 100]
        rate = sum(1 for r in chunk if r["cache_hit"]) / len(chunk)
        print(f"  queries {start + 1}-{start + len(chunk)}: hit rate {rate:.2f}")

    print("by wording:")
    for variant in ("original", "noisy", "paraphrase"):
        group = [r for r in rows if r["variant"] == variant]
        if group:
            h = sum(1 for r in group if r["cache_hit"])
            print(f"  {variant.ljust(10)} {len(group):4d} queries, {h:4d} hits ({h / len(group):.2f})")

    print(f"asked before (same question, any wording): {len(repeats)} queries")
    print(f"  caught by exact cache   : {len(captured)}")
    print(f"  MISSED opportunities    : {len(missed)}  (a semantic cache could catch these)")
    print(f"  cost of missed ones     : ${sum(r['cost_usd'] for r in missed):.6f}")

    print(f"cost without cache    : ${nocache_cost:.6f}")
    print(f"cost with cache       : ${actual_cost:.6f}")
    print(f"saved                 : ${saved_cost:.6f}  ({saved_cost / nocache_cost:.0%})" if nocache_cost else "saved: n/a")
    print(f"mean latency, no cache: {mean(r['latency_ms'] + r['saved_latency_ms'] for r in rows):.0f} ms")
    print(f"mean latency, cache   : {mean(r['latency_ms'] for r in rows):.0f} ms")
    print("answers reused from earlier measurements:", counters["from_memo"])
    print("new live LLM calls in this run          :", counters["live_calls"])
    print("results file          :", out_path)


if __name__ == "__main__":
    main()

