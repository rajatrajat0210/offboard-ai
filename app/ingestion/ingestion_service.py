
from app.ingestion.chunker import TextChunker
from app.embeddings.base import EmbeddingProvider
from app.vectorstore.base import VectorStore
from app.domain.document import Document


class IngestionService:

    def __init__(
        self,
        chunker: TextChunker,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore
    ):
        self.chunker = chunker
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def ingest(self, document: Document) -> None:

        # Step 1: Split original document
        chunks = self.chunker.chunk_document(document)

        if len(chunks) == 0:
            return

        # Step 2: Extract text from each chunk
        chunk_contents = [chunk.content for chunk in chunks]

        # Step 3: Generate embeddings
        embeddings = self.embedding_provider.embed_documents(
            chunk_contents
        )

        # Step 4: Store documents and embeddings
        self.vector_store.add(
            documents=chunk_contents,
            embeddings=embeddings
        )
