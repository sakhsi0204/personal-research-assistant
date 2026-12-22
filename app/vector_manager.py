from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class VectorManager:
    """Keyword search over text chunks using TF-IDF.

    This is the keyword-search baseline. Dense embeddings (FAISS) and
    hybrid search are added in later roadmap steps.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.text_chunks = []
        self.vectors = None

    def create_embeddings(self, chunks):

        if not chunks:
            raise ValueError("chunks must be a non-empty list of strings")

        if not all(isinstance(chunk, str) for chunk in chunks):
            raise TypeError("every chunk must be a string")

        self.text_chunks = list(chunks)
        self.vectors = self.vectorizer.fit_transform(self.text_chunks)

    def search(self, query, top_k=3):

        if self.vectors is None:
            raise RuntimeError("call create_embeddings() before search()")

        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        query_vector = self.vectorizer.transform([query])

        similarities = cosine_similarity(
            query_vector,
            self.vectors
        )[0]

        # Highest score first; chunks with equal scores keep their original order
        ranked = (-similarities).argsort(kind="stable")

        results = []

        for idx in ranked[:top_k]:
            results.append(self.text_chunks[idx])

        return results
