
import pytest

import app.rag.retriever as retriever_module

from app.rag.chunker import chunk_text, chunk_documents
from app.rag.loader import load_document
from app.rag.retriever import Retriever


# --------------------------------------------------
# TEST 1: Empty Text
# --------------------------------------------------

def test_chunk_text_returns_empty_for_empty_input():

    result = chunk_text("")

    assert result == []


# --------------------------------------------------
# TEST 2: Short Text
# --------------------------------------------------

def test_chunk_text_preserves_short_text():

    text = "VPN authentication troubleshooting."

    result = chunk_text(text)

    assert len(result) == 1
    assert result[0] == text


# --------------------------------------------------
# TEST 3: Long Text Chunking
# --------------------------------------------------

def test_chunk_text_splits_long_text():

    text = (
        "VPN authentication troubleshooting "
        "requires checking user credentials. "
    ) * 20

    chunks = chunk_text(
        text=text,
        chunk_size=120,
        overlap=20,
    )

    assert len(chunks) > 1
    assert all(
        0 < len(chunk) <= 120
        for chunk in chunks
    )


# --------------------------------------------------
# TEST 4: Metadata Preservation
# --------------------------------------------------

def test_chunk_documents_preserves_metadata():

    documents = [
        {
            "text": "VPN authentication troubleshooting. " * 20,
            "metadata": {
                "source": "vpn_guide.md",
                "page": 1,
                "file_type": "md",
            },
        }
    ]

    chunks = chunk_documents(
        documents=documents,
        chunk_size=100,
        overlap=20,
    )

    assert len(chunks) > 1

    for index, chunk in enumerate(chunks):
        assert chunk["metadata"]["source"] == "vpn_guide.md"
        assert chunk["metadata"]["page"] == 1
        assert chunk["metadata"]["file_type"] == "md"
        assert chunk["metadata"]["chunk_index"] == index


# --------------------------------------------------
# TEST 5: Invalid Chunking Configuration
# --------------------------------------------------

@pytest.mark.parametrize(
    "chunk_size, overlap",
    [
        (0, 0),
        (100, 100),
        (100, -1),
    ],
)
def test_chunk_text_rejects_invalid_settings(
    chunk_size,
    overlap,
):

    with pytest.raises(ValueError):
        chunk_text(
            text="VPN troubleshooting",
            chunk_size=chunk_size,
            overlap=overlap,
        )


# --------------------------------------------------
# TEST 6: Markdown Document Loading
# --------------------------------------------------

def test_load_markdown_document(tmp_path):

    file_path = tmp_path / "vpn_guide.md"

    file_path.write_text(
        "# VPN Troubleshooting\n"
        "Check your username and password.",
        encoding="utf-8",
    )

    documents = load_document(str(file_path))

    assert len(documents) == 1
    assert "VPN Troubleshooting" in documents[0]["text"]
    assert documents[0]["metadata"]["source"] == "vpn_guide.md"
    assert documents[0]["metadata"]["file_type"] == "md"


# --------------------------------------------------
# TEST 7: Unsupported Document Format
# --------------------------------------------------

def test_loader_rejects_unsupported_format(tmp_path):

    file_path = tmp_path / "guide.docx"

    file_path.write_text(
        "Unsupported document",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_document(str(file_path))


# --------------------------------------------------
# TEST 8: Retriever Returns Search Results
# --------------------------------------------------

def test_retriever_returns_formatted_results(monkeypatch):

    class FakeEmbedding:

        def __init__(self):
            self.query = None

        def encode_text(self, text):
            self.query = text
            return [0.1, 0.2, 0.3]


    class FakeVectorStore:

        def __init__(self):
            self.last_top_k = None
            self.last_embedding = None

        def get_collection_count(self):
            return 2

        def search(self, query_embedding, top_k):

            self.last_embedding = query_embedding
            self.last_top_k = top_k

            return {
                "documents": [
                    "Check VPN credentials.",
                    "Check internet connectivity.",
                ],
                "metadatas": [
                    {
                        "source": "vpn_guide.md",
                        "page": 1,
                        "chunk_index": 0,
                    },
                    {
                        "source": "network_guide.md",
                        "page": 2,
                        "chunk_index": 1,
                    },
                ],
                "distances": [0.2, 0.4],
            }


    embedding = FakeEmbedding()
    vector_store = FakeVectorStore()

    monkeypatch.setattr(
        retriever_module,
        "get_embedding_model",
        lambda: embedding,
    )

    monkeypatch.setattr(
        retriever_module,
        "get_vector_store",
        lambda: vector_store,
    )

    retriever = Retriever()

    results = retriever.search(
        query="  VPN authentication failure  ",
        top_k=2,
    )

    assert len(results) == 2

    assert embedding.query == "VPN authentication failure"

    assert vector_store.last_top_k == 2

    assert results[0]["metadata"]["source"] == "vpn_guide.md"

    assert results[0]["distance"] == 0.2

    assert results[1]["text"] == "Check internet connectivity."


# --------------------------------------------------
# TEST 9: Empty Knowledge Base
# --------------------------------------------------

def test_retriever_handles_empty_knowledge_base(monkeypatch):

    class FakeEmbedding:

        def encode_text(self, text):
            raise AssertionError(
                "Embedding should not run for an empty collection."
            )


    class EmptyVectorStore:

        def get_collection_count(self):
            return 0


    monkeypatch.setattr(
        retriever_module,
        "get_embedding_model",
        lambda: FakeEmbedding(),
    )

    monkeypatch.setattr(
        retriever_module,
        "get_vector_store",
        lambda: EmptyVectorStore(),
    )

    retriever = Retriever()

    results = retriever.search("VPN problem")

    assert results == []


# --------------------------------------------------
# TEST 10: Empty Search Query
# --------------------------------------------------

def test_retriever_rejects_empty_query(monkeypatch):

    class FakeEmbedding:

        def encode_text(self, text):
            return [0.1, 0.2]


    class FakeVectorStore:

        def get_collection_count(self):
            return 1


    monkeypatch.setattr(
        retriever_module,
        "get_embedding_model",
        lambda: FakeEmbedding(),
    )

    monkeypatch.setattr(
        retriever_module,
        "get_vector_store",
        lambda: FakeVectorStore(),
    )

    retriever = Retriever()

    with pytest.raises(ValueError):
        retriever.search("   ")
