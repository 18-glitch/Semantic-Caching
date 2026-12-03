import threading
import time

from src.llm import SMALL_MODEL, generate
from src.rag import NOT_FOUND, SYSTEM_PROMPT, _get_retriever, build_prompt
from src.semantic_cache import PairVerifier, SemanticCache

MAX_QUESTION_CHARS = 500
SNIPPET_CHARS = 300


class RAGSystem:
    """Cache, retrieval, skip rule and small model in one query() call."""

    def __init__(self, skip_bar=0.46, top_k=10, model=SMALL_MODEL, verify_threshold=0.95, sim_gate=0.60, 
                 n_candidates=3, max_entries=2000, allow_server_key=False, require_key=True):
        self.retriever = _get_retriever()
        self.skip_bar = skip_bar
        self.top_k = top_k
        self.model = model
        # public mode: never spend the server's own key on a visitor's question
        self.allow_server_key = allow_server_key
        self.require_key = require_key
        self.cache = SemanticCache(
            self.retriever.embedding_manager, PairVerifier(),
            sim_gate=sim_gate, verify_threshold=verify_threshold,
            n_candidates=n_candidates, max_entries=max_entries,
        )
        self._lock = threading.Lock()
        self.counts = {"queries": 0, "cache_exact": 0, "cache_semantic": 0,
                       "skipped": 0, "model": 0, "needs_key": 0, "errors": 0}
        self.retriever.retrieve("warm up", top_k=1)  # the first call is slow
        self.cache.verifier.score_many("warm up", ["warm up now"])

    @staticmethod
    def _blank():
        return {
            "status": "ok", "answer": None, "route": None, "message": "",
            "matched_question": None, "similarity": None, "verifier_score": None,
            "top_similarity": None, "chunks": [],
            "cost_usd": 0.0, "saved_cost_usd": 0.0,
            "latency_ms": 0.0, "retrieval_ms": 0.0, "generation_ms": 0.0,
            "input_tokens": 0, "output_tokens": 0, "model": None,
        }

    def _count(self, key):
        with self._lock:
            self.counts[key] = self.counts.get(key, 0) + 1

    @staticmethod
    def _finish(result, start):
        result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return result

    def stats(self):
        with self._lock:
            return {**self.counts, "cache_entries": len(self.cache)}

    def query(self, question, api_key=None):
        start = time.perf_counter()
        result = self._blank()
        self._count("queries")

        if not isinstance(question, str) or not question.strip():
            result.update(status="empty_query", message="Please type a question.")
            return self._finish(result, start)
        question = question.strip()
        if len(question) > MAX_QUESTION_CHARS:
            result.update(status="too_long",
                          message=f"Please keep questions under {MAX_QUESTION_CHARS} characters.")
            return self._finish(result, start)
        if self.require_key and not api_key:
            self._count("needs_key")
            result.update(status="needs_key", route="needs_key",
                          message="Paste your own Groq API key to use the demo.")
            return self._finish(result, start)
        # 1. the cache (exact match, then similar questions checked by the cross-encoder)
        with self._lock:
            hit = self.cache.get(question, self.model, top_k=self.top_k)
        if hit is not None:
            tier = hit.get("cache_tier", "exact")
            result.update(
                answer=hit["answer"], route=f"cache_{tier}", model=hit.get("model"),
                matched_question=hit.get("query"), similarity=hit.get("cache_similarity"),
                verifier_score=hit.get("cache_verifier_score"),
                saved_cost_usd=hit.get("cost_usd", 0.0),
                message=("Served from the cache: the same question asked before."
                         if tier == "exact"
                         else "Served from the cache: a reworded version of an earlier question."),
            )
            self._count(result["route"])
            return self._finish(result, start)

        # 2. a miss: retrieve
        t0 = time.perf_counter()
        chunks = self.retriever.retrieve(question, top_k=self.top_k)
        result["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        top_sim = max((c["similarity_score"] for c in chunks), default=0.0)
        result["top_similarity"] = round(top_sim, 3)
        result["chunks"] = [
            {
                "source": c["metadata"].get("source"),
                "page": int(c["metadata"].get("page", 0)) + 1,
                "similarity": round(c["similarity_score"], 3),
                "text": c["document"][:SNIPPET_CHARS],
            }
            for c in chunks
        ]

        # 3. the router
        if not chunks or top_sim < self.skip_bar:
            result.update(
                answer=NOT_FOUND, route="skipped",
                message=(f"No model call: the best matching text (similarity {top_sim:.2f}) is "
                         f"below the skip bar of {self.skip_bar:.2f}, so the question looks off-topic."),
            )
        else:
            if not api_key and not self.allow_server_key:
                self._count("needs_key")
                result.update(
                    status="needs_key", route="needs_key",
                    message=("This question is not in the cache yet, so it needs a model call. "
                             "Paste your own Groq API key to continue."),
                )
                return self._finish(result, start)

            gen = generate(
                build_prompt(question, chunks), model=self.model, system=SYSTEM_PROMPT,
                api_key=api_key, throttle=False, max_retries=2,
            )
            if gen["error"]:
                self._count("errors")
                result.update(status="error", route="error", message=gen["error"])
                return self._finish(result, start)
            result.update(
                answer=gen["text"].strip(), route="model", model=gen["model"],
                input_tokens=gen["input_tokens"], output_tokens=gen["output_tokens"],
                cost_usd=gen["cost_usd"], generation_ms=gen["latency_ms"],
                message=f"Answered by the small model using the top {len(chunks)} retrieved chunks.",
            )

        # 4. remember the answer, with the ids of the chunks it used
        record = {
            "status": "ok", "answer": result["answer"], "query": question,
            "model": result["model"], "cost_usd": result["cost_usd"],
            "retrieved_ids": [c["id"] for c in chunks],
            "retrieval_scores": [c["similarity_score"] for c in chunks],
        }
        with self._lock:
            self.cache.put(question, self.model, record, top_k=self.top_k)
        self._count(result["route"])
        return self._finish(result, start)
