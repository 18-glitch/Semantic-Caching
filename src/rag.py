import sys
import time

from src.embeddings import EmbeddingManager
from src.llm import LARGE_MODEL, generate
from src.metrics import log_record
from src.retriever import RAGRetriever
from src.vector_store import VectorStoreManager

TOP_K = 5
NOT_FOUND = "I could not find this in the documents."

SYSTEM_PROMPT = (
    "You answer questions using only the context provided. "
    "If the context does not contain the answer, say you could not find it "
    "in the documents. Be concise."
)

_retriever = None


def _get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = RAGRetriever(EmbeddingManager(), VectorStoreManager())
    return _retriever


def build_prompt(query, chunks):
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        label = f"{meta.get('source', 'unknown')}, page {int(meta.get('page', 0)) + 1}"
        blocks.append(f"[{i}] ({label})\n{chunk['document']}")
    context = "\n\n".join(blocks)
    return f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"


def answer(query, model=LARGE_MODEL, top_k=TOP_K, log=True):
    record = {
        "query": query if isinstance(query, str) else str(query),
        "answer": None,
        "status": None,
        "error": None,
        "retrieved_ids": [],
        "retrieval_scores": [],
        "sources": [],
        "model": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "retrieval_ms": 0.0,
        "generation_ms": 0.0,
        "latency_ms": 0.0,
        "retries": 0,
    }

    clean = query.strip() if isinstance(query, str) else ""
    if not clean:
        record["status"] = "empty_query"
    else:
        try:
            retriever = _get_retriever()
            start = time.perf_counter()
            chunks = retriever.retrieve(clean, top_k=top_k)
            record["retrieval_ms"] = (time.perf_counter() - start) * 1000
        except Exception as e:
            chunks = None
            record["status"] = "retrieval_error"
            record["error"] = f"{type(e).__name__}: {e}"

        if chunks is not None:
            record["retrieved_ids"] = [c["id"] for c in chunks]
            record["retrieval_scores"] = [round(c["similarity_score"], 4) for c in chunks]
            record["sources"] = [
                f"{c['metadata'].get('source')}:{c['metadata'].get('page')}"
                for c in chunks
            ]

            if not chunks:
                record["status"] = "no_context"
                record["answer"] = NOT_FOUND
            else:
                gen = generate(build_prompt(clean, chunks), model=model, system=SYSTEM_PROMPT)
                record["model"] = gen["model"]
                record["input_tokens"] = gen["input_tokens"]
                record["output_tokens"] = gen["output_tokens"]
                record["cost_usd"] = gen["cost_usd"]
                record["generation_ms"] = gen["latency_ms"]
                record["retries"] = gen["retries"]
                if gen["error"]:
                    record["status"] = "llm_error"
                    record["error"] = gen["error"]
                else:
                    record["status"] = "ok"
                    record["answer"] = gen["text"].strip()

    # throttle waits and retry sleeps are deliberately not part of latency
    record["latency_ms"] = round(record["retrieval_ms"] + record["generation_ms"], 1)
    record["retrieval_ms"] = round(record["retrieval_ms"], 1)
    record["generation_ms"] = round(record["generation_ms"], 1)

    if log:
        log_record(record)
    return record


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    question = " ".join(sys.argv[1:])
    result = answer(question)

    print(result["answer"] or f"[{result['status']}] {result['error'] or ''}")
    print("---")
    print("status  :", result["status"])
    print("sources :", result["sources"])
    print("tokens  :", result["input_tokens"], "in /", result["output_tokens"], "out")
    print(f"cost    : ${result['cost_usd']:.6f}")
    print(
        f"latency : {result['latency_ms']:.0f} ms "
        f"(retrieval {result['retrieval_ms']:.0f}, generation {result['generation_ms']:.0f})"
    )
