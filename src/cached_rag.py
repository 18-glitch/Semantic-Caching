import time

from src.cache import ExactCache, compute_corpus_version
from src.llm import LARGE_MODEL
from src.metrics import log_record
from src.rag import TOP_K, _get_retriever, answer


def make_cache(max_entries=1000, ttl_seconds=None):
    """An exact cache tied to the current contents of the vector store."""
    store = _get_retriever().vector_store
    return ExactCache(
        max_entries=max_entries,
        ttl_seconds=ttl_seconds,
        corpus_version=compute_corpus_version(store),
    )


def cached_answer(query, cache, model=LARGE_MODEL, top_k=TOP_K, log=True, answer_fn=None):
    start = time.perf_counter()
    hit = cache.get(query, model, top_k=top_k)
    lookup_ms = (time.perf_counter() - start) * 1000

    if hit is not None:
        record = dict(hit)
        record.update(
            matched_query=hit.get("query"),
            query=query if isinstance(query, str) else str(query),
            cache_hit=True,
            saved_cost_usd=hit.get("cost_usd", 0.0),
            saved_latency_ms=hit.get("latency_ms", 0.0),
            cost_usd=0.0,
            input_tokens=0,
            output_tokens=0,
            retrieval_ms=0.0,
            generation_ms=0.0,
            retries=0,
            latency_ms=round(lookup_ms, 3),
            cache_lookup_ms=round(lookup_ms, 3),
        )
    else:
        fn = answer_fn or answer
        record = fn(query, model=model, top_k=top_k, log=False)
        cache.put(query, model, record, top_k=top_k)  # stores only good answers
        # time spent searching the cache counts toward a miss as well
        record["latency_ms"] = round(record["latency_ms"] + lookup_ms, 3)
        record.update(
            matched_query=None,
            cache_hit=False,
            saved_cost_usd=0.0,
            saved_latency_ms=0.0,
            cache_lookup_ms=round(lookup_ms, 3),
        )

    if log:
        log_record(record)
    return record
