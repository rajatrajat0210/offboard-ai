import pytest

from app.embeddings.base import EmbeddingProvider


def test_embedding_provider_cannot_be_instantiated():

    with pytest.raises(TypeError):
        EmbeddingProvider()


def test_incomplete_provider_cannot_be_instantiated():

    class IncompleteProvider(EmbeddingProvider):

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 2.0]

    with pytest.raises(TypeError):
        IncompleteProvider()


def test_complete_provider_can_be_instantiated():

    class FakeEmbeddingProvider(EmbeddingProvider):

        def embed_documents(
            self,
            texts: list[str]
        ) -> list[list[float]]:
            return [[1.0, 2.0] for _ in texts]

        def embed_query(
            self,
            text: str
        ) -> list[float]:
            return [1.0, 2.0]

    provider = FakeEmbeddingProvider()

    assert isinstance(provider, EmbeddingProvider)

    assert provider.embed_query("test") == [1.0, 2.0]

    assert provider.embed_documents(
        ["document one", "document two"]
    ) == [
        [1.0, 2.0],
        [1.0, 2.0],
    ]