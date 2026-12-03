import hashlib
import sys
from pathlib import Path

from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.embeddings import EmbeddingManager
from src.vector_store import VectorStoreManager

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = PROJECT_ROOT / "data" / "pdfs"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
MIN_CHUNK_CHARS = 30
EMBED_BATCH = 64


def load_pdfs(folder=PDF_DIR):
    folder = Path(folder)
    if not folder.is_dir():
        print(f"PDF folder not found: {folder}")
        return [], [], []

    pdf_files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )
    if not pdf_files:
        print(f"No PDF files in {folder}")
        return [], [], []

    docs, loaded, failed = [], [], []
    for pdf in pdf_files:
        try:
            pages = PyPDFLoader(str(pdf)).load()
        except Exception as e:
            failed.append((pdf.name, str(e)))
            continue

        loaded.append(pdf.name)
        kept = 0
        for page in pages:
            text = page.page_content
            if not text or not text.strip():
                continue
            page_number = int(page.metadata.get("page") or 0)
            # whitelist metadata: only what we need, filename only (no full path)
            docs.append(Document(
                page_content=text,
                metadata={"source": pdf.name, "page": page_number},
            ))
            kept += 1
        if kept == 0:
            print(f"Warning: no extractable text in {pdf.name} (scanned PDF?)")

    print(f"PDFs loaded: {len(loaded)}, failed: {len(failed)}, pages with text: {len(docs)}")
    for name, err in failed:
        print(f"  failed: {name}: {err}")
    return docs, loaded, failed


def split_doc(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
              min_chars=MIN_CHUNK_CHARS):
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    raw_chunks = splitter.split_documents(documents)

    kept = []
    counters = {}
    for chunk in raw_chunks:
        text = chunk.page_content.strip()
        if len(text) < min_chars:
            continue
        key = (chunk.metadata["source"], chunk.metadata["page"])
        index = counters.get(key, 0)
        counters[key] = index + 1
        chunk.page_content = text
        chunk.metadata["chunk_index"] = index
        kept.append(chunk)

    print(f"Chunks kept: {len(kept)} (dropped {len(raw_chunks) - len(kept)} short ones)")
    return kept


def make_chunk_id(chunk):
    m = chunk.metadata
    raw = f"{m['source']}|{m['page']}|{m['chunk_index']}|{chunk.page_content}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def ingest(reset=False):
    docs, loaded, failed = load_pdfs()
    if not loaded:
        print("Nothing loaded, store left unchanged.")
        return

    chunks = split_doc(docs)
    ids = [make_chunk_id(c) for c in chunks]

    seen = set()
    unique_chunks = []
    unique_ids = []
    for chunk, chunk_id in zip(chunks, ids):
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        unique_chunks.append(chunk)
        unique_ids.append(chunk_id)
    chunks, ids = unique_chunks, unique_ids

    # embed everything first, so a failure here leaves the store untouched
    vectors = []
    if chunks:
        embedder = EmbeddingManager()
        for start in range(0, len(chunks), EMBED_BATCH):
            texts = [c.page_content for c in chunks[start:start + EMBED_BATCH]]
            vectors.extend(embedder.generate_embedding(texts))

    store = VectorStoreManager()
    if reset:
        store.reset()
    else:
        # replace old chunks of every file we just re-read (handles edited PDFs)
        for source in loaded:
            store.delete_by_source(source)

    store.add_documents(chunks, vectors, ids)

    print("---- ingestion summary ----")
    print("files loaded   :", len(loaded))
    print("files failed   :", len(failed))
    print("chunks stored  :", len(chunks))
    print("total in store :", store.count())


if __name__ == "__main__":
    ingest(reset="--reset" in sys.argv)
