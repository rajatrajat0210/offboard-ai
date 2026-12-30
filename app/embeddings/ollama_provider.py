from ollama import Client

from app.core.config import Settings
from app.embeddings.base import EmbeddingProvider


class OllamaEmbeddingProvider(EmbeddingProvider):

    def __init__(self, settings: Settings):
        self.model = settings.embedding_model

        self.client = Client(
            host=settings.ollama_base_url
        )

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        if not texts:
            return []
        
        prefixed_texts = [
            f"search_document: {text}"
            for text in texts
        ]

        response = self.client.embed(
            model=self.model,
            input=prefixed_texts
        )

        return response.embeddings

    def embed_query(
        self,
        text: str
    ) -> list[float]:

        if not text.strip():
            raise ValueError("Query cannot be empty")


        response = self.client.embed(
            model=self.model,
            input=f"search_query: {text}"
        )

        return response.embeddings[0]