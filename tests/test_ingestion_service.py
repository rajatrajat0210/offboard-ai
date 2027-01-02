
from app.ingestion.ingestion_service import IngestionService
from app.ingestion.chunker import TextChunker
from app.embeddings.base import EmbeddingProvider
from app.vectorstore.base import VectorStore
from app.domain.document import Document


class FakeEmbeddingProvider(EmbeddingProvider):

    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class FakeVectorStore(VectorStore):

    def __init__(self):
        self.documents = []
        self.embeddings = []
        self.add_calls = 0

    def add(self, documents, embeddings):
        self.add_calls += 1
        self.documents.extend(documents)
        self.embeddings.extend(embeddings)

    def search(self, query_vector, top_k):
        return []


def create_service():
    chunker = TextChunker(chunk_size=4, chunk_overlap=2)
    provider = FakeEmbeddingProvider()
    vector_store = FakeVectorStore()

    service = IngestionService(
        chunker=chunker,
        embedding_provider=provider,
        vector_store=vector_store
    )

    return service, provider, vector_store


def test_ingestion_stores_all_chunks():

    service, provider, vector_store = create_service()

    document = Document(
        id="doc-101",
        content="one two three four five six seven eight",
        metadata={"department": "Engineering"}
    )

    service.ingest(document)

    assert len(vector_store.documents) == 3
    assert len(vector_store.embeddings) == 3


def test_ingestion_generates_embeddings():

    service, provider, vector_store = create_service()

    document = Document(
        id="doc-101",
        content="one two three four five six seven eight"
    )

    service.ingest(document)

    assert provider.calls == 1
    assert len(vector_store.embeddings) == 3


def test_ingestion_stores_correct_chunk_content():

    service, provider, vector_store = create_service()

    document = Document(
        id="doc-101",
        content="one two three four five six seven eight"
    )

    service.ingest(document)

    assert vector_store.documents == [
        "one two three four",
        "three four five six",
        "five six seven eight"
    ]


def test_ingestion_calls_vector_store_once():

    service, provider, vector_store = create_service()

    document = Document(
        id="doc-101",
        content="one two three four five six seven eight"
    )

    service.ingest(document)

    assert vector_store.add_calls == 1


def test_ingestion_empty_document():

    service, provider, vector_store = create_service()

    document = Document(
        id="doc-101",
        content=""
    )

    service.ingest(document)

    assert provider.calls == 0
    assert vector_store.add_calls == 0
    assert vector_store.documents == []
    assert vector_store.embeddings == []


def test_ingestion_does_not_modify_original_document():

    service, provider, vector_store = create_service()

    document = Document(
        id="doc-101",
        content="one two three four five six seven eight",
        metadata={"department": "Engineering"}
    )

    original_content = document.content
    original_metadata = document.metadata.copy()

    service.ingest(document)

    assert document.content == original_content
    assert document.metadata == original_metadata
