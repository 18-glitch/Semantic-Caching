import copy
import hashlib
import time
import unicodedata
from collections import OrderedDict


def normalize_query(query):
    """Lowercase, collapse whitespace, drop trailing ? . ! (nothing else)."""
    if not isinstance(query, str):
        return ""
    text = unicodedata.normalize("NFKC", query)
    text = " ".join(text.lower().split())
    return text.rstrip(" ?.!")


def compute_corpus_version(store):
    """Changes whenever any chunk is added, removed or edited (ids are content hashes)."""
    data = store.collection.get(include=[])
    ids = sorted(data["ids"])
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:16]


class ExactCache:
    def __init__(self, max_entries=1000, ttl_seconds=None,
                 corpus_version="", prompt_version="v1", clock=time.monotonic):
        if max_entries is None or max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive or None")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.corpus_version = corpus_version
        self.prompt_version = prompt_version
        self._clock = clock
        self._entries = OrderedDict()
        self._counts = {
            "hits": 0, "misses": 0, "puts": 0,
            "evictions": 0, "expirations": 0, "rejected": 0,
        }

    def make_key(self, query, model, top_k=5):
        normalized = normalize_query(query)
        if not normalized:
            return None
        parts = (normalized, str(model), str(top_k), self.prompt_version, self.corpus_version)
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    @staticmethod
    def _is_cacheable(record):
        return (
            isinstance(record, dict)
            and record.get("status") == "ok"
            and bool((record.get("answer") or "").strip())
        )

    def get(self, query, model, top_k=5):
        key = self.make_key(query, model, top_k)
        if key is None:
            return None

        entry = self._entries.get(key)
        if entry is None:
            self._counts["misses"] += 1
            return None

        if self.ttl_seconds is not None and self._clock() - entry["created"] > self.ttl_seconds:
            del self._entries[key]
            self._counts["expirations"] += 1
            self._counts["misses"] += 1
            return None

        self._entries.move_to_end(key)
        entry["hits"] += 1
        self._counts["hits"] += 1
        return copy.deepcopy(entry["record"])

    def put(self, query, model, record, top_k=5):
        key = self.make_key(query, model, top_k)
        if key is None or not self._is_cacheable(record):
            self._counts["rejected"] += 1
            return False

        self._entries[key] = {
            "record": copy.deepcopy(record),
            "created": self._clock(),
            "hits": 0,
        }
        self._entries.move_to_end(key)
        self._counts["puts"] += 1

        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self._counts["evictions"] += 1
        return True

    def clear(self):
        self._entries.clear()

    def __len__(self):
        return len(self._entries)

    def stats(self):
        lookups = self._counts["hits"] + self._counts["misses"]
        return {
            **self._counts,
            "size": len(self._entries),
            "hit_rate": self._counts["hits"] / lookups if lookups else 0.0,
        }
