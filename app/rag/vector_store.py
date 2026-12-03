
import hashlib

import chromadb

from app.core.config import get_settings


class VectorStore:

    def __init__(self):
        settings = get_settings()

        # Create persistent ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(settings.chroma_path)
        )

        # Create or retrieve the knowledge base collection
        self.collection = self.client.get_or_create_collection(
            name="opsdesk_knowledge_base",
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _generate_id(metadata: dict) -> str:
        """Generate a stable ID for each document chunk."""

        unique_key = (
            f"{metadata['source']}:"
            f"{metadata['page']}:"
            f"{metadata['chunk_index']}"
        )

        return hashlib.sha256(
            unique_key.encode("utf-8")
        ).hexdigest()

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> None:
        """Store document chunks and their embeddings."""

        if not chunks:
            return

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must be equal."
            )

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:

            if not isinstance(chunk, dict):
                raise ValueError(
                    "Each chunk must be a dictionary."
                )

            text = chunk.get("text")
            metadata = chunk.get("metadata")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    "Chunk text cannot be empty."
                )

            if not isinstance(metadata, dict):
                raise ValueError(
                    "Chunk metadata must be a dictionary."
                )

            required_fields = [
                "source",
                "page",
                "chunk_index",
            ]

            for field in required_fields:
                if field not in metadata:
                    raise ValueError(
                        f"Missing metadata field: {field}"
                    )

            if not isinstance(metadata["source"], str):
                raise ValueError(
                    "Metadata source must be a string."
                )

            if not metadata["source"].strip():
                raise ValueError(
                    "Metadata source cannot be empty."
                )

            ids.append(
                self._generate_id(metadata)
            )

            documents.append(text.strip())

            metadatas.append(metadata)

        # Validate embedding vectors before modifying the collection.
        for embedding in embeddings:

            if not isinstance(embedding, list) or not embedding:
                raise ValueError(
                    "Each embedding must be a non-empty list."
                )

        # Remove previous chunks from the same sources.
        # This prevents outdated chunks remaining after re-ingestion.
        sources = {
            metadata["source"]
            for metadata in metadatas
        }

        for source in sources:
            self.delete_source(source)

        # Store the latest chunks and embeddings.
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def delete_source(self, source: str) -> None:
        """
        Delete all indexed chunks belonging to a document.
        """

        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                "Source cannot be empty."
            )

        self.collection.delete(
            where={"source": source}
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
    ) -> dict:
        """Retrieve the closest chunks using cosine distance."""

        if not query_embedding:
            raise ValueError(
                "Query embedding cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        total_chunks = self.collection.count()

        if total_chunks == 0:
            return {
                "documents": [],
                "metadatas": [],
                "distances": [],
            }

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_chunks),
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        return {
            "documents": results["documents"][0],
            "metadatas": results["metadatas"][0],
            "distances": results["distances"][0],
        }

    def get_collection_count(self) -> int:
        """Return the number of stored chunks."""

        return self.collection.count()


_vector_store = None


def get_vector_store() -> VectorStore:
    """Return a shared VectorStore instance."""

    global _vector_store

    if _vector_store is None:
        _vector_store = VectorStore()

    return _vector_store
