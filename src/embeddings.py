from sentence_transformers import SentenceTransformer #Converts Text into Embeddings

class EmbeddingManager:
    def __init__(self,model_name = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        print("loading model ...", self.model_name)
        self.model = SentenceTransformer(self.model_name)
        print("dimension = ", self.model.get_sentence_embedding_dimension())

    def generate_embedding(self,text):
        embeddings = self.model.encode(text, normalize_embeddings=True,show_progress_bar=False)
        return embeddings