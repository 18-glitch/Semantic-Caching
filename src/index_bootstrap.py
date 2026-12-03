import gzip
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.vector_store import VectorStoreManager

INDEX_REPO = os.environ.get("INDEX_REPO", "18-glitch/semcache-index")


def ensure_index():
    """Make sure the vector store has chunks in it; on a fresh server, load them
    from the private Hugging Face dataset. Returns the number of chunks."""
    store = VectorStoreManager()
    if store.count() > 0:
        return store.count()

        token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "The vector index is empty. Build it first: python scripts\\download_pdfs.py, "
            "then python -m src.ingest. (On a server you can instead set HF_TOKEN and "
            "INDEX_REPO to load a prebuilt index.)"
        )

    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(repo_id=INDEX_REPO, repo_type="dataset", token=token))
    with gzip.open(folder / "chunks.json.gz", "rt", encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(folder / "embeddings.npy")
    if len(chunks) != len(embeddings):
        raise RuntimeError("chunks and embeddings do not match in the downloaded index")

    docs = [SimpleNamespace(page_content=c["document"], metadata=c["metadata"]) for c in chunks]
    ids = [c["id"] for c in chunks]
    store.add_documents(docs, embeddings, ids)
    return store.count()
