from app.embeddings.base import EmbeddingProvider
from app.retrieval.semantic_retriever import SemanticRetriever
from app.vectorstore.in_memory import InMemoryVectorStore


class FakeEmbeddingProvider(EmbeddingProvider):

    def __init__(self):
        self.document_embedding_calls = 0
        self.query_embedding_calls = 0

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        vectors = {
            "Redis": [1.0, 0.0],
            "Laptop": [0.0, 1.0],
            "Database": [0.5, 0.5]
        }

        self.document_embedding_calls += 1

        return [vectors[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_embedding_calls += 1
        return [1.0, 0.0]


def test_retrieve_returns_most_relevant_document():

    provider = FakeEmbeddingProvider()
    vector_store = InMemoryVectorStore()

    retriever = SemanticRetriever(
        provider,
        vector_store
    )

    documents = ["Laptop", "Database", "Redis"]

    retriever.index(documents)

    results = retriever.retrieve(
        query="What is Redis",
        top_k=2
    )

    assert len(results) == 2
    assert results[0][0] == "Redis"
    assert results[0][1] == 1.0

def test_repeated_searches_do_not_reembed_documents():

    provider = FakeEmbeddingProvider()
    vector_store = InMemoryVectorStore()

    retriever = SemanticRetriever(
        provider,
        vector_store
    )

    documents = ["Redis", "Laptop", "Database"]

    retriever.index(documents)

    retriever.retrieve("What is Redis?", top_k=2)
    retriever.retrieve("How does Redis work?", top_k=2)
    retriever.retrieve("How do I restart Redis?", top_k=2)

    assert provider.document_embedding_calls == 1
    assert provider.query_embedding_calls == 3