import pytest

from app.core.config import Settings
from app.vectorstore.chroma_store import ChromaVectorStore


@pytest.fixture
def settings(tmp_path):
    return Settings(
        chroma_persist_dir=str(tmp_path),
        chroma_collection_name="test_offboardai"
    )


def test_chroma_search_returns_most_relevant_document(settings):

    store = ChromaVectorStore(settings)

    documents = ["Laptop", "Database", "Redis"]

    embeddings = [
        [0.0, 1.0],
        [0.5, 0.5],
        [1.0, 0.0]
    ]

    store.add(documents, embeddings)

    results = store.search([1.0, 0.0], top_k=2)

    assert len(results) == 2
    assert results[0][0] == "Redis"
    assert results[0][1] == pytest.approx(1.0)


def test_chroma_data_persists_after_reopening(settings):

    store1 = ChromaVectorStore(settings)

    documents = ["Redis", "PostgreSQL"]
    embeddings = [
        [1.0, 0.0],
        [0.0, 1.0]
    ]

    store1.add(documents, embeddings)

    # Reopen the same persistent database
    store2 = ChromaVectorStore(settings)

    results = store2.search(
        query_vector=[1.0, 0.0],
        top_k=2
    )

    assert len(results) == 2
    assert results[0][0] == "Redis"
    assert results[0][1] == pytest.approx(1.0)