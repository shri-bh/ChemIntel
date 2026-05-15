import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class RAGEngine:

    def __init__(self):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.documents = []
        self.index = None

    # ✅ THIS MUST EXIST (your error fix)
    def build(self, documents):

        self.documents = documents

        embeddings = self.embedder.encode(documents)
        embeddings = np.array(embeddings).astype("float32")

        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def search(self, query, top_k=3):

        query_vec = self.embedder.encode([query])
        query_vec = np.array(query_vec).astype("float32")

        faiss.normalize_L2(query_vec)

        distances, indices = self.index.search(query_vec, top_k)

        return [self.documents[i] for i in indices[0]]