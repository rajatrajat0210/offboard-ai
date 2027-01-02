import pytest

from app.vectorstore.chroma_store import ChromaVectorStore
from app.core.config import Settings
from app.retrieval.semantic_retriever import SemanticRetriever


class FakeEmbeddingProvider:

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = {
            "Redis": [1.0, 0.0],
            "Laptop": [0.0, 1.0],
            "Database": [0.5, 0.5]
        }

        return [vectors[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def test_chroma_semantic_retriever(tmp_path):

    settings = Settings(
        chroma_persist_dir=str(tmp_path),
        chroma_collection_name="test_chroma_semantic_retriever"
    )

    provider = FakeEmbeddingProvider()
    store = ChromaVectorStore(settings)

    retriever = SemanticRetriever(provider, store)

    documents = ["Redis", "Laptop", "Database"]

    retriever.index(documents)

    results = retriever.retrieve(query="Redis", top_k=2)

    assert len(results) == 2
    assert results[0][0] == "Redis"
    assert results[0][1] == pytest.approx(1.0)