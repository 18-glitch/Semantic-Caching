import copy
import hashlib
import time
from collections import OrderedDict

import numpy as np

from src.cache import normalize_query

CROSS_MODEL = "cross-encoder/quora-distilroberta-base"


class PairVerifier:
    """Cross-encoder duplicate check, averaged over both orders."""

    def __init__(self, model_name=CROSS_MODEL):
        from sentence_transformers import CrossEncoder
        print("loading cross-encoder:", model_name)
        self.model = CrossEncoder(model_name)

    def score_many(self, query, candidates):
        if not candidates:
            return []
        pairs = [(query, c) for c in candidates] + [(c, query) for c in candidates]
        raw = np.asarray(
            self.model.predict(pairs, batch_size=32, show_progress_bar=False), dtype=float
        )
        if raw.min() < 0 or raw.max() > 1:
            raw = 1.0 / (1.0 + np.exp(-raw))
        n = len(candidates)
        return [float(x) for x in (raw[:n] + raw[n:]) / 2]


class SemanticCache:
    def __init__(self, embedder, verifier, sim_gate=0.60, verify_threshold=0.95,
                 n_candidates=3, semantic=True, max_entries=1000, ttl_seconds=None,
                 corpus_version="", prompt_version="v1", clock=time.monotonic):
        if max_entries is None or max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive or None")
        if n_candidates < 1:
            raise ValueError("n_candidates must be at least 1")
        self.embedder = embedder
        self.verifier = verifier
        self.sim_gate = sim_gate
        self.verify_threshold = verify_threshold
        self.n_candidates = n_candidates
        self.semantic = semantic
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.corpus_version = corpus_version
        self.prompt_version = prompt_version
        self._clock = clock

        self._entries = OrderedDict()
        self._ids = []
        self._matrix = None
        self._dirty = True
        self._pending = None  # (normalized query, embedding) from the last lookup
        self._counts = {
            "hits_exact": 0, "hits_semantic": 0, "misses": 0, "puts": 0,
            "evictions": 0, "expirations": 0, "rejected": 0,
            "verifier_pairs": 0, "verifier_rejects": 0,
        }

    def _exact_key(self, norm, model, top_k):
        parts = (norm, str(model), str(top_k), self.prompt_version, self.corpus_version)
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    def _embed(self, text):
        vec = np.asarray(self.embedder.generate_embedding([text])[0], dtype=float)
        return vec / max(float(np.linalg.norm(vec)), 1e-12)

    def _expired(self, entry):
        return (self.ttl_seconds is not None
                and self._clock() - entry["created"] > self.ttl_seconds)

    def _rebuild(self):
        self._ids = list(self._entries)
        if self._ids:
            self._matrix = np.stack([self._entries[k]["vec"] for k in self._ids])
        else:
            self._matrix = None
        self._dirty = False

    @staticmethod
    def _is_cacheable(record):
        return (
            isinstance(record, dict)
            and record.get("status") == "ok"
            and bool((record.get("answer") or "").strip())
        )

    @staticmethod
    def _result(entry, tier, similarity, score):
        record = copy.deepcopy(entry["record"])
        record.update(
            cache_tier=tier,
            cache_similarity=round(float(similarity), 4),
            cache_verifier_score=None if score is None else round(float(score), 4),
        )
        return record

    def get(self, query, model, top_k=5):
        norm = normalize_query(query)
        if not norm:
            return None
        key = self._exact_key(norm, model, top_k)

        # tier 1: exact match
        entry = self._entries.get(key)
        if entry is not None:
            if self._expired(entry):
                del self._entries[key]
                self._dirty = True
                self._counts["expirations"] += 1
            else:
                self._entries.move_to_end(key)
                entry["hits"] += 1
                self._counts["hits_exact"] += 1
                return self._result(entry, "exact", 1.0, None)

        # tier 2: nearest neighbours, then the cross-encoder decides
        if not self.semantic or not self._entries:
            self._pending = None
            self._counts["misses"] += 1
            return None

        vec = self._embed(query)
        self._pending = (norm, vec)
        if self._dirty:
            self._rebuild()
        sims = self._matrix @ vec

        candidates = []
        for idx in np.argsort(-sims):
            similarity = float(sims[idx])
            if similarity < self.sim_gate:
                break
            k = self._ids[idx]
            e = self._entries[k]
            if e["model"] != model or e["top_k"] != top_k or self._expired(e):
                continue
            candidates.append((k, e, similarity))
            if len(candidates) >= self.n_candidates:
                break

        if not candidates:
            self._counts["misses"] += 1
            return None

        scores = self.verifier.score_many(query, [e["text"] for _, e, _ in candidates])
        self._counts["verifier_pairs"] += len(candidates)
        best = int(np.argmax(scores))
        if scores[best] >= self.verify_threshold:
            k, e, similarity = candidates[best]
            self._entries.move_to_end(k)
            e["hits"] += 1
            self._counts["hits_semantic"] += 1
            return self._result(e, "semantic", similarity, scores[best])

        self._counts["verifier_rejects"] += 1
        self._counts["misses"] += 1
        return None

    def put(self, query, model, record, top_k=5):
        norm = normalize_query(query)
        if not norm or not self._is_cacheable(record):
            self._counts["rejected"] += 1
            return False
        key = self._exact_key(norm, model, top_k)

        vec = None
        if self.semantic:
            if self._pending is not None and self._pending[0] == norm:
                vec = self._pending[1]
            else:
                vec = self._embed(query)
        self._pending = None

        self._entries[key] = {
            "text": query.strip(),
            "vec": vec,
            "record": copy.deepcopy(record),
            "model": model,
            "top_k": top_k,
            "created": self._clock(),
            "hits": 0,
        }
        self._entries.move_to_end(key)
        self._dirty = True
        self._counts["puts"] += 1

        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self._counts["evictions"] += 1
        return True

    def _evict(self, keys):
        for key in keys:
            del self._entries[key]
        if keys:
            self._dirty = True
            self._counts["invalidated"] = self._counts.get("invalidated", 0) + len(keys)
        return len(keys)

    def invalidate_chunks(self, chunk_ids):
        """A document changed or was deleted: evict every answer that used its chunks."""
        changed = set(chunk_ids)
        if not changed:
            return 0
        stale = [
            key for key, entry in self._entries.items()
            if changed.intersection(entry["record"].get("retrieved_ids") or [])
        ]
        return self._evict(stale)

    def invalidate_weak(self, min_top_similarity):
        """A document was added: evict answers built on weak retrieval,
        because the new text may now be able to answer them."""
        stale = []
        for key, entry in self._entries.items():
            scores = entry["record"].get("retrieval_scores") or []
            if not scores or max(scores) < min_top_similarity:
                stale.append(key)
        return self._evict(stale)

    def clear(self):
        self._entries.clear()
        self._dirty = True

    def __len__(self):
        return len(self._entries)

    def stats(self):
        hits = self._counts["hits_exact"] + self._counts["hits_semantic"]
        lookups = hits + self._counts["misses"]
        return {
            **self._counts,
            "size": len(self._entries),
            "hit_rate": hits / lookups if lookups else 0.0,
        }
