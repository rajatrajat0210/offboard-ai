from app.embeddings.base import EmbeddingProvider
from app.vectorstore.base import VectorStore


class SemanticRetriever:

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore
    ):
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def index(self, documents: list[str]) -> None:
        document_vectors = self.embedding_provider.embed_documents(documents)
        self.vector_store.add(documents, document_vectors)

    def retrieve(
        self,
        query: str,
        top_k: int = 3
    ) -> list[tuple[str, float]]:

        query_vector = self.embedding_provider.embed_query(query)
        return self.vector_store.search(query_vector, top_k)