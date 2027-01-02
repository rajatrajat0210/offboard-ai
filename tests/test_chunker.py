
from app.ingestion.chunker import TextChunker
import pytest
from app.domain.document import Document


def test_normal_chunking():
    chunker = TextChunker(chunk_size=4, chunk_overlap=2)
    text = "one two three four five six seven eight"

    results = chunker.chunk(text)

    assert results == [
        "one two three four",
        "three four five six",
        "five six seven eight"
    ]


def test_chunking_zero_overlap():
    chunker = TextChunker(chunk_size=4, chunk_overlap=0)
    text = "one two three four five six"

    results = chunker.chunk(text)

    assert results == [
        "one two three four",
        "five six"
    ]


def test_chunking_shorter_text():
    chunker = TextChunker(chunk_size=10, chunk_overlap=2)
    text = "one two three"

    results = chunker.chunk(text)

    assert results == ["one two three"]


def test_chunking_empty_input():
    chunker = TextChunker(chunk_size=4, chunk_overlap=2)

    results = chunker.chunk("")

    assert results == []


def test_chunking_invalid_size():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=-2, chunk_overlap=0)


def test_chunking_invalid_overlap():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=4, chunk_overlap=-1)


def test_chunking_overlap_equal_to_size():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=4, chunk_overlap=4)

def test_chunking_single_word():
    chunker = TextChunker(chunk_size=4, chunk_overlap=2)

    results = chunker.chunk("Redis")

    assert results == ["Redis"]
from app.domain.document import Document

def test_chunk_document_returns_document_objects():

    chunker = TextChunker(chunk_size=4, chunk_overlap=2)

    document = Document(
        id="doc-101",
        content="one two three four five six seven eight",
        metadata={"department": "Engineering"}
    )

    results = chunker.chunk_document(document)

    assert len(results) == 3
    assert all(isinstance(chunk, Document) for chunk in results)

def test_chunk_document_generates_unique_ids():

    chunker = TextChunker(chunk_size=4, chunk_overlap=2)

    document = Document(
        id="doc-101",
        content="one two three four five six seven eight"
    )

    results = chunker.chunk_document(document)

    ids = [chunk.id for chunk in results]

    assert len(ids) == len(set(ids))


def test_chunk_document_preserves_metadata():

    chunker = TextChunker(chunk_size=4, chunk_overlap=2)

    document = Document(
        id="doc-101",
        content="one two three four five six seven eight",
        metadata={"department": "Engineering"}
    )

    results = chunker.chunk_document(document)

    for chunk in results:
        assert chunk.metadata == document.metadata
        assert chunk.metadata is not document.metadata


def test_chunk_document_preserves_chunk_content():

    chunker = TextChunker(chunk_size=4, chunk_overlap=2)

    document = Document(
        id="doc-101",
        content="one two three four five six seven eight"
    )

    results = chunker.chunk_document(document)

    assert [chunk.content for chunk in results] == [
        "one two three four",
        "three four five six",
        "five six seven eight"
    ]