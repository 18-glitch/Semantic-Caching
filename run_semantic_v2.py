import argparse
import json
import sys
import time
from pathlib import Path

from run_stream import load_memo, make_answer_fn, mean
from src.cache import compute_corpus_version, normalize_query
from src.cached_rag import cached_answer
from src.llm import LARGE_MODEL, SMALL_MODEL
from src.rag import TOP_K, _get_retriever
from src.semantic_cache import PairVerifier, SemanticCache

PROJECT_ROOT = Path(__file__).resolve().parent
STREAM_FILE = PROJECT_ROOT / "data" / "eval" / "stream_v2.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"


class TimedEmbedder:
    def __init__(self, inner):
        self.inner = inner
        self.seconds = 0.0
        self.calls = 0

    def generate_embedding(self, texts):
        start = time.perf_counter()
        out = self.inner.generate_embedding(texts)
        self.seconds += time.perf_counter() - start
        self.calls += len(texts)
        return out


class TimedVerifier:
    def __init__(self, inner):
        self.inner = inner
        self.seconds = 0.0
        self.pairs = 0

    def score_many(self, query, candidates):
        start = time.perf_counter()
        out = self.inner.score_many(query, candidates)
        self.seconds += time.perf_counter() - start
        self.pairs += len(candidates)
        return out


def replay(stream, cache, model, answer_fn, memo):
    first_intent = {}
    seen = set()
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

        repeat_intent = item["intent"] in seen
        seen.add(item["intent"])
        own = memo.get(key) or {}

        rows.append({
            "i": item["i"],
            "intent": item["intent"],
            "variant": item["variant"],
            "query": item["query"],
            "cache_hit": r["cache_hit"],
            "tier": r.get("cache_tier"),
            "matched_query": r.get("matched_query"),
            "matched_intent": matched_intent,
            "false_hit": false_hit,
            "repeat_intent": repeat_intent,
            "similarity": r.get("cache_similarity"),
            "verifier_score": r.get("cache_verifier_score"),
            "cost_usd": r["cost_usd"],
            "own_cost_usd": own.get("cost_usd", 0.0),
            "latency_ms": r["latency_ms"],
            "own_latency_ms": own.get("latency_ms", 0.0),
            "lookup_ms": r["cache_lookup_ms"],
        })
    return rows


def metrics(rows):
    n = len(rows)
    hits = [r for r in rows if r["cache_hit"]]
    semantic = [r for r in hits if r["tier"] == "semantic"]
    false_hits = [r for r in hits if r["false_hit"]]
    near = [r for r in rows if r["variant"] == "near_miss"]
    repeats = [r for r in rows if r["repeat_intent"]]
    captured = [r for r in repeats if r["cache_hit"] and not r["false_hit"]]
    nocache_cost = sum(r["own_cost_usd"] for r in rows)
    actual_cost = sum(r["cost_usd"] for r in rows)
    correct_saved = sum(r["own_cost_usd"] for r in hits if not r["false_hit"])
    return {
        "hit_rate": len(hits) / n,
        "exact": len(hits) - len(semantic),
        "semantic": len(semantic),
        "false_hits": len(false_hits),
        "false_share": len(false_hits) / len(semantic) if semantic else 0.0,
        "near_false": sum(1 for r in near if r["false_hit"]),
        "near_n": len(near),
        "missed": len(repeats) - len(captured),
        "ceiling": len(repeats) / n,
        "saved_pct": (nocache_cost - actual_cost) / nocache_cost if nocache_cost else 0.0,
        "saved_correct_pct": correct_saved / nocache_cost if nocache_cost else 0.0,
        "latency": mean(r["latency_ms"] for r in rows),
        "latency_nocache": mean(r["own_latency_ms"] for r in rows),
        "lookup": mean(r["lookup_ms"] for r in rows),
    }


def cut(text, n=60):
    text = text or ""
    return text if len(text) <= n else text[:n - 3] + "..."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["large", "small"], default="small")
    parser.add_argument("--thresholds", default="0.50,0.80,0.90,0.95,0.98")
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--gate", type=float, default=0.60)
    parser.add_argument("--show", default="0.95", help="threshold whose false hits are listed")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if not STREAM_FILE.exists():
        raise SystemExit(f"Not found: {STREAM_FILE}. Run build_stream_v2.py first.")
    stream = [json.loads(l) for l in STREAM_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    model = LARGE_MODEL if args.model == "large" else SMALL_MODEL
    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]

    memo, memo_path = load_memo(args.model)
    counters = {"from_memo": 0, "live_calls": 0}
    answer_fn = make_answer_fn(memo, memo_path, counters)

    distinct = {}
    for item in stream:
        distinct.setdefault(normalize_query(item["query"]), item["query"])
    missing = [q for k, q in distinct.items() if k not in memo]
    if missing:
        print(f"{len(missing)} stream strings have no stored answer yet: fetching them (live LLM calls)")
        for q in missing:
            answer_fn(q, model=model, top_k=TOP_K)

    retriever = _get_retriever()
    base_embedder = retriever.embedding_manager
    corpus_version = compute_corpus_version(retriever.vector_store)
    base_verifier = PairVerifier()

    # warm up both models so the first query is not unfairly slow
    base_embedder.generate_embedding(["warm up"])
    base_verifier.score_many("warm up", ["warm up now"])

    print(f"model: {model} | queries: {len(stream)} | gate {args.gate} | candidates {args.candidates}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    configs = [("exact only", None)] + [(f"t={t:.2f}", t) for t in thresholds]
    results = {}
    emb_seconds = emb_calls = ver_seconds = ver_pairs = 0

    for label, threshold in configs:
        embedder = TimedEmbedder(base_embedder)
        verifier = TimedVerifier(base_verifier)
        cache = SemanticCache(
            embedder, verifier,
            sim_gate=args.gate,
            verify_threshold=threshold if threshold is not None else 1.0,
            n_candidates=args.candidates,
            semantic=threshold is not None,
            max_entries=10000,
            corpus_version=corpus_version,
        )
        rows = replay(stream, cache, model, answer_fn, memo)
        results[label] = (rows, metrics(rows))
        emb_seconds += embedder.seconds
        emb_calls += embedder.calls
        ver_seconds += verifier.seconds
        ver_pairs += verifier.pairs

        safe = label.replace(" ", "_").replace("=", "")
        out_path = RESULTS_DIR / f"stream_v2_semantic_{args.model}_{safe}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  finished {label}")

    print("\n---- semantic cache on stream v2 (test questions only) ----")
    cols = ["config", "hit rate", "exact", "semantic", "false hits", "false/sem",
            "near-miss served", "missed", "saved", "saved (correct)", "mean ms", "lookup ms"]
    print("  ".join(c.ljust(len(c)) for c in cols))
    for label, _ in configs:
        m = results[label][1]
        cells = [
            label.ljust(len(cols[0])),
            f"{m['hit_rate']:.2f}".rjust(len(cols[1])),
            str(m["exact"]).rjust(len(cols[2])),
            str(m["semantic"]).rjust(len(cols[3])),
            str(m["false_hits"]).rjust(len(cols[4])),
            f"{m['false_share']:.0%}".rjust(len(cols[5])),
            f"{m['near_false']}/{m['near_n']}".rjust(len(cols[6])),
            str(m["missed"]).rjust(len(cols[7])),
            f"{m['saved_pct']:.0%}".rjust(len(cols[8])),
            f"{m['saved_correct_pct']:.0%}".rjust(len(cols[9])),
            f"{m['latency']:.0f}".rjust(len(cols[10])),
            f"{m['lookup']:.1f}".rjust(len(cols[11])),
        ]
        print("  ".join(cells))

    first = results[configs[0][0]][1]
    print(f"\nbest possible hit rate (perfect cache, no false hits): {first['ceiling']:.2f}")
    print(f"mean latency with no cache: {first['latency_nocache']:.0f} ms")
    if emb_calls:
        print(f"query embedding time : {emb_seconds / emb_calls * 1000:.1f} ms each")
    if ver_pairs:
        print(f"cross-encoder time   : {ver_seconds / ver_pairs * 1000:.1f} ms per candidate pair (both orders)")

    show_label = f"t={float(args.show):.2f}"
    if show_label in results:
        wrong = [r for r in results[show_label][0] if r["false_hit"]]
        print(f"\n---- false hits at {show_label}: {len(wrong)} ----")
        for r in wrong[:12]:
            print(f"[{r['variant']}] sim {r['similarity']} verifier {r['verifier_score']}")
            print("   asked  :", cut(r["query"]))
            print("   served :", cut(r["matched_query"]))
            print("   intent asked", r["intent"], "| intent served", r["matched_intent"])

    print("\nlive LLM calls in this run:", counters["live_calls"])


if __name__ == "__main__":
    main()
