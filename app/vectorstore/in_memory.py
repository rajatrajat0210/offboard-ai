from app.vectorstore.base import VectorStore
from app.retrieval.similarity import cosine_similarity


class InMemoryVectorStore(VectorStore):

    def __init__(self):
        self.documents: list[str] = []
        self.embeddings: list[list[float]] = []

    def add(
        self,
        documents: list[str],
        embeddings: list[list[float]]
    ) -> None:

        if len(documents) != len(embeddings):
            raise ValueError(
                "Every document must have one embedding"
            )

        for vector in embeddings:
            if vector is None or len(vector) == 0:
                raise ValueError("Embedding cannot be empty")

        self.documents.extend(documents)
        self.embeddings.extend(embeddings)

    def search(
        self,
        query_vector: list[float],
        top_k: int
    ) -> list[tuple[str, float]]:

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        results = []

        for document, embedding in zip(
            self.documents,
            self.embeddings
        ):
            score = cosine_similarity(
                query_vector,
                embedding
            )

            results.append((document, score))

        results.sort(
            key=lambda item: item[1],
            reverse=True
        )

        return results[:top_k]