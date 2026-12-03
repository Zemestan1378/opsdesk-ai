
from app.core.config import get_settings
from app.rag.embeddings import get_embedding_model
from app.rag.vector_store import get_vector_store


class Retriever:

    def __init__(self):
        self.embedding_model = get_embedding_model()
        self.vector_store = get_vector_store()
        self.top_k = get_settings().top_k

    def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict]:
        """
        Search the IT knowledge base using semantic similarity.
        """

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k is None:
            top_k = self.top_k

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # Check whether the knowledge base contains documents.
        total_chunks = self.vector_store.get_collection_count()

        if total_chunks == 0:
            return []

        # Convert the user query into an embedding.
        query_embedding = self.embedding_model.encode_text(
            query.strip()
        )

        # Retrieve the most relevant chunks.
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        retrieved_chunks = []

        for text, metadata, distance in zip(
            results["documents"],
            results["metadatas"],
            results["distances"],
        ):
            retrieved_chunks.append({
                "text": text,
                "metadata": metadata,
                "distance": float(distance),
            })

        return retrieved_chunks


_retriever = None


def get_retriever() -> Retriever:
    global _retriever

    if _retriever is None:
        _retriever = Retriever()

    return _retriever
