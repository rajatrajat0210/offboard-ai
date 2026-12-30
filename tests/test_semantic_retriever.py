from app.embeddings.base import EmbeddingProvider
from app.retrieval.semantic_retriever import SemanticRetriever


class FakeEmbeddingProvider(EmbeddingProvider):

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        vectors = {
            "Redis": [1.0, 0.0],
            "Laptop": [0.0, 1.0],
            "Database": [0.5, 0.5]
        }

        return [vectors[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def test_retrieve_returns_most_relevant_document():

    provider = FakeEmbeddingProvider()
    retriever = SemanticRetriever(provider)

    results = retriever.retrieve(
        query="Restart Redis",
        documents=["Laptop", "Database", "Redis"],
        top_k=1
    )

    assert len(results) == 1
    assert results[0][0] == "Redis"
    assert results[0][1] == 1.0