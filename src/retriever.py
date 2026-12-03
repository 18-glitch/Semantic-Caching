class RAGRetriever:
    def __init__(self, embedding_manager, vector_store):
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store

    def embed_query(self, query):
        return self.embedding_manager.generate_embedding([query])[0]

    def retrieve(self, query, top_k=5, score_threshold=0.0, query_embedding=None):
        if not isinstance(query, str) or not query.strip():
            return []
        if top_k < 1:
            return []

        count = self.vector_store.count()
        if count == 0:
            return []

        if query_embedding is None:
            query_embedding = self.embed_query(query.strip())
        if hasattr(query_embedding, "tolist"):
            vector = query_embedding.tolist()
        else:
            vector = list(query_embedding)

        results = self.vector_store.collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, count),
        )

        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        retrieved = []
        rows = zip(ids, documents, metadatas, distances)
        for rank, (doc_id, document, metadata, distance) in enumerate(rows, start=1):
            # valid only because the collection uses cosine distance
            similarity = 1.0 - distance
            if similarity >= score_threshold:
                retrieved.append({
                    "id": doc_id,
                    "document": document,
                    "metadata": metadata or {},
                    "distance": distance,
                    "similarity_score": similarity,
                    "rank": rank,
                })
        return retrieved
