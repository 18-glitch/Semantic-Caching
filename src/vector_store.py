import os
import chromadb

PRIMITIVE_TYPES = (str, int, float, bool)


class VectorStoreManager:
    def __init__(self, persist_directory="data/vector_store", collection_name="pdf_documents"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _create_collection(self):
        # cosine, so that similarity = 1 - distance is correct
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Vector store collections for pdf embeddings"},
            configuration={"hnsw": {"space": "cosine"}},
        )

    def _initialize_store(self):
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self._create_collection()
        print("Initialized store with collection =", self.collection_name)
        print("Documents in collection =", self.collection.count())

    def count(self):
        return self.collection.count()

    @staticmethod
    def _clean_metadata(raw):
        # Chroma accepts only str / int / float / bool values (None is rejected)
        return {k: v for k, v in dict(raw).items() if isinstance(v, PRIMITIVE_TYPES)}

    def add_documents(self, documents, embeddings, ids):
        if not (len(documents) == len(embeddings) == len(ids)):
            raise ValueError("documents, embeddings and ids must have the same length")
        if len(ids) == 0:
            return 0  # Chroma raises on empty lists
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate ids in one call")

        metadatas = []
        contents = []
        vectors = []
        for doc, emb in zip(documents, embeddings):
            meta = self._clean_metadata(doc.metadata)
            meta["content_length"] = len(doc.page_content)
            metadatas.append(meta)
            contents.append(doc.page_content)
            vectors.append(emb.tolist() if hasattr(emb, "tolist") else list(emb))

        # Chroma rejects a single call above its max batch size
        batch_size = self.client.get_max_batch_size()
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.collection.upsert(
                ids=ids[start:end],
                metadatas=metadatas[start:end],
                documents=contents[start:end],
                embeddings=vectors[start:end],
            )

        print("Chunks upserted :", len(ids))
        print("Docs in collection :", self.collection.count())
        return len(ids)

    def delete_by_source(self, source):
        if not source:
            raise ValueError("source must be a non-empty string")
        self.collection.delete(where={"source": source})

    def reset(self):
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass  # collection did not exist yet
        self.collection = self._create_collection()
