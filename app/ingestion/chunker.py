from app.domain.document import Document
import copy
import uuid

class TextChunker:

    def __init__(self, chunk_size: int, chunk_overlap: int):

        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be non-negative and smaller than chunk_size"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap


    def chunk(self, text: str) -> list[str]:

        words = text.strip().split()
        chunks = []

        step = self.chunk_size - self.chunk_overlap
        start = 0

        while start < len(words):

            chunk_words = words[start:start + self.chunk_size]

            chunks.append(" ".join(chunk_words))

            if start + self.chunk_size >= len(words):
                break

            start += step

        return chunks

    def chunk_document(self, document: Document) -> list[Document]:

        if not document:
            return []

        chunks = self.chunk(document.content)

        documents = []

        for chunk_text in chunks:
            documents.append(
                Document(
                    id=str(uuid.uuid4()),
                    content=chunk_text,
                    metadata=document.metadata.copy()
                )
            )

        return documents 




