from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):

    @abstractmethod
    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:
        """Convert multiple documents into embedding vectors."""
        pass

    @abstractmethod
    def embed_query(
        self,
        text: str
    ) -> list[float]:
        """Convert a search query into an embedding vector."""
        pass