import pytest

from app.vectorstore.in_memory import InMemoryVectorStore


def test_add_stores_documents_and_embeddings():

    store = InMemoryVectorStore()

    store.add(
        documents=["Redis", "Laptop"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]]
    )

    assert len(store.documents) == 2
    assert len(store.embeddings) == 2


def test_search_returns_most_relevant_document():

    store = InMemoryVectorStore()

    store.add(
        documents=["Laptop", "Redis"],
        embeddings=[[0.0, 1.0], [1.0, 0.0]]
    )

    results = store.search(
        query_vector=[1.0, 0.0],
        top_k=1
    )

    assert results == [("Redis", 1.0)]


def test_add_rejects_mismatched_lengths():

    store = InMemoryVectorStore()

    with pytest.raises(ValueError):
        store.add(
            documents=["Redis", "Laptop"],
            embeddings=[[1.0, 0.0]]
        )

    assert store.documents == []
    assert store.embeddings == []


def test_search_rejects_invalid_top_k():

    store = InMemoryVectorStore()

    with pytest.raises(ValueError):
        store.search(
            query_vector=[1.0, 0.0],
            top_k=0
        )