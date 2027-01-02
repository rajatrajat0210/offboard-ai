import chromadb
import uuid

from app.core.config import Settings
from app.vectorstore.base import VectorStore


class ChromaVectorStore(VectorStore):

    def __init__(self, settings: Settings):
        self.client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir
        )

        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_name,
            configuration={
                "hnsw": {
                    "space": "cosine"
                }
            }
        )
    
    def add(self,documents: list[str], embeddings: list[list[float]]) -> None:

        if len(documents) != len(embeddings):
            raise ValueError(
                "Every document must have one embedding"
            )

        for vector in embeddings:
            if vector is None or len(vector) == 0:
                raise ValueError("Embedding cannot be empty")
        
        if not documents:
            return

        ids = [str(uuid.uuid4()) for _ in documents]

        self.collection.add(ids=ids,documents=documents,embeddings=embeddings)

    def search(
        self,
        query_vector: list[float],
        top_k: int
    ) -> list[tuple[str, float]]:

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if not query_vector:
            raise ValueError("Query vector cannot be empty")

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results = top_k
        )

        documents = results["documents"][0]
        distances = results["distances"][0]

        return [
            (document, 1 - distance)
            for document, distance in zip(documents, distances)
        ]



