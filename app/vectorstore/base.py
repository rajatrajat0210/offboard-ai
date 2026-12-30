from abc import ABC, abstractmethod


class VectorStore(ABC):

    @abstractmethod
    def add(
        self,
        documents: list[str],
        embeddings: list[list[float]]
    ) -> None:
        pass

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        top_k: int
    ) -> list[tuple[str, float]]:
        pass