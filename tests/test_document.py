from app.domain.document import Document
import pytest
from pydantic import ValidationError

def test_document():
    document = Document(id="1", content="test")
    assert document.id == "1"
    assert document.content == "test"
    assert document.metadata == {}

def test_document_with_metadata():
    document = Document(id="1", content="test", metadata={"source": "test"})
    assert document.id == "1"
    assert document.content == "test"
    assert document.metadata == {"source": "test"}

def test_document_no_shared_metadata():
    document1 = Document(id="1",content="test")
    document2 = Document(id="2",content="test")
    assert document1.metadata == document2.metadata
    assert document1.metadata is not document2.metadata

def test_document_missing_id():
    with pytest.raises(ValidationError):
        Document(content="test")

def test_document_missing_content():
    with pytest.raises(ValidationError):
        Document(id="1")

def test_document_missing_id_and_content():
    with pytest.raises(ValidationError):
        Document()