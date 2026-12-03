import argparse
import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

from run_stream import load_memo, make_answer_fn
from src.cache import normalize_query
from src.cached_rag import cached_answer
from src.llm import LARGE_MODEL, SMALL_MODEL
from src.rag import _get_retriever
from src.semantic_cache import PairVerifier, SemanticCache

PROJECT_ROOT = Path(__file__).resolve().parent
STREAM_FILE = PROJECT_ROOT / "data" / "eval" / "stream_v2.jsonl"

NOT_FOUND_PHRASES = ("could not find", "couldn't find", "cannot find", "can't find", "not find")
WEAK_BARS = (0.50, 0.55, 0.60, 0.65, 0.70)


def clone_cache(cache):
    """Copy of a filled cache (entries are copied, models are shared)."""
    new = SemanticCache(
        cache.embedder, cache.verifier,
        sim_gate=cache.sim_gate, verify_threshold=cache.verify_threshold,
        n_candidates=cache.n_candidates, semantic=cache.semantic,
        max_entries=cache.max_entries, ttl_seconds=cache.ttl_seconds,
        corpus_version=cache.corpus_version, prompt_version=cache.prompt_version,
    )
    new._entries = OrderedDict((k, dict(v)) for k, v in cache._entries.items())
    new._dirty = True
    return new


def run_pass(stream, cache, model, answer_fn):
    rows = []
    for item in stream:
        r = cached_answer(item["query"], cache, model=model, log=False, answer_fn=answer_fn)
        rows.append({
            "hit": r["cache_hit"],
            "matched": normalize_query(r.get("matched_query") or ""),
            "ids": r.get("retrieved_ids") or [],
            "cost": r["cost_usd"],
        })
    return rows


def chunk_ids_by_source(store):
    data = store.collection.get(include=["metadatas"])
    groups = defaultdict(list)
    for chunk_id, meta in zip(data["ids"], data["metadatas"]):
        groups[(meta or {}).get("source", "unknown")].append(chunk_id)
    return groups


def cited(entry):
    return set(entry["record"].get("retrieved_ids") or [])


def is_not_found(entry):
    text = (entry["record"].get("answer") or "").lower()
    return any(p in text for p in NOT_FOUND_PHRASES)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["large", "small"], default="small")
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--source", default="lora.pdf")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if not STREAM_FILE.exists():
        raise SystemExit(f"Not found: {STREAM_FILE}. Run build_stream_v2.py first.")
    stream = [json.loads(l) for l in STREAM_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    model = LARGE_MODEL if args.model == "large" else SMALL_MODEL

    memo, memo_path = load_memo(args.model)
    counters = {"from_memo": 0, "live_calls": 0}
    answer_fn = make_answer_fn(memo, memo_path, counters)

    retriever = _get_retriever()
    groups = chunk_ids_by_source(retriever.vector_store)
    if args.source not in groups:
        raise SystemExit(f"Source {args.source!r} not in the store. Choose one of: {sorted(groups)}")

    embedder = retriever.embedding_manager
    verifier = PairVerifier()
    embedder.generate_embedding(["warm up"])
    verifier.score_many("warm up", ["warm up now"])

    # no corpus version in the key: invalidation is explicit (the Phase 5 policy)
    cache = SemanticCache(
        embedder, verifier, sim_gate=0.60, verify_threshold=args.threshold,
        n_candidates=3, max_entries=10000,
    )
    print(f"filling the cache with {len(stream)} queries (threshold {args.threshold}) ...")
    fill = run_pass(stream, cache, model, answer_fn)
    total = len(cache)
    nocache_cost = sum((memo.get(normalize_query(i["query"])) or {}).get("cost_usd", 0.0) for i in stream)
    print(f"cache entries: {total} | fill hit rate {sum(r['hit'] for r in fill) / len(fill):.2f}")

    # ---- part 1: a document changes ----
    print("\n---- 1. a document changes: share of the cache evicted ----")
    print("source".ljust(34), "chunks".rjust(7), "evicted".rjust(8), "share".rjust(7))
    results = []
    all_ok = True
    for source, ids in groups.items():
        c = clone_cache(cache)
        changed = set(ids)
        evicted = c.invalidate_chunks(changed)
        all_ok = all_ok and all(not (cited(e) & changed) for e in c._entries.values())
        results.append((source, len(ids), evicted))
    for source, n_chunks, evicted in sorted(results, key=lambda r: -r[2]):
        print(source.ljust(34), str(n_chunks).rjust(7), str(evicted).rjust(8),
              f"{evicted / total:.0%}".rjust(7))
    avg = sum(r[2] for r in results) / len(results) / total
    print(f"average share evicted: {avg:.0%}   (a full flush always evicts 100%)")
    print("no surviving answer cites a changed chunk:", "PASS" if all_ok else "FAIL")

    # ---- part 2: a document is added ----
    print("\n---- 2. a document is added: answers built on weak retrieval ----")
    entries = list(cache._entries.values())
    total_nf = sum(1 for e in entries if is_not_found(e))
    print(f"entries that are 'could not find' answers: {total_nf} of {total}")
    print("bar".ljust(6), "evicted".rjust(8), "of which not-found".rjust(20), "not-found left behind".rjust(23))
    for bar in WEAK_BARS:
        weak = [e for e in entries
                if not (e["record"].get("retrieval_scores") or []) or max(e["record"]["retrieval_scores"]) < bar]
        c = clone_cache(cache)
        evicted = c.invalidate_weak(bar)
        assert evicted == len(weak)
        nf = sum(1 for e in weak if is_not_found(e))
        print(f"{bar:.2f}".ljust(6), str(evicted).rjust(8), str(nf).rjust(20), str(total_nf - nf).rjust(23))

    # ---- part 3: end to end ----
    changed = set(groups[args.source])
    print(f"\n---- 3. {args.source} changes: replay the stream again under three policies ----")
    print("policy".ljust(24), "entries".rjust(8), "hit rate".rjust(9),
          "stale served".rjust(13), "cost".rjust(10), "extra cost".rjust(11))
    base_cost = None
    for label in ("no invalidation", "chunk-level", "full flush"):
        c = clone_cache(cache)
        if label == "chunk-level":
            c.invalidate_chunks(changed)
        elif label == "full flush":
            c.clear()
        survivors = {normalize_query(e["text"]) for e in c._entries.values()}
        start_entries = len(c)
        rows = run_pass(stream, c, model, answer_fn)
        stale = sum(1 for r in rows if r["hit"] and r["matched"] in survivors and (set(r["ids"]) & changed))
        cost = sum(r["cost"] for r in rows)
        if base_cost is None:
            base_cost = cost
        print(label.ljust(24), str(start_entries).rjust(8),
              f"{sum(r['hit'] for r in rows) / len(rows):.2f}".rjust(9),
              str(stale).rjust(13), f"${cost:.6f}".rjust(10), f"${cost - base_cost:.6f}".rjust(11))
    print(f"cost of the same 400 queries with no cache at all: ${nocache_cost:.6f}")
    print("stale served = answers served from entries that cited the changed paper before it changed")
    print("live LLM calls in this run:", counters["live_calls"])


if __name__ == "__main__":
    main()
