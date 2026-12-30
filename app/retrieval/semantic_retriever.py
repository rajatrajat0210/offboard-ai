from app.embeddings.base import EmbeddingProvider
from app.retrieval.similarity import cosine_similarity


class SemanticRetriever:

    def __init__(self, embedding_provider: EmbeddingProvider):
        self.embedding_provider = embedding_provider

    def retrieve(
        self,
        query: str,
        documents: list[str],
        top_k: int = 3
    ) -> list[tuple[str, float]]:

        document_vectors = self.embedding_provider.embed_documents(documents)
        query_vector = self.embedding_provider.embed_query(query)

        results = []

        for document, vector in zip(documents, document_vectors):
            score = cosine_similarity(query_vector, vector)
            results.append((document, score))

        results.sort(key=lambda item: item[1], reverse=True)

        return results[:top_k]