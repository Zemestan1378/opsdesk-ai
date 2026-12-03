
from sentence_transformers import SentenceTransformer

from app.core.config import get_settings


class EmbeddingModel:

    def __init__(self):
        settings = get_settings()

        self.model_name = settings.embedding_model

        # Load the multilingual embedding model
        self.model = SentenceTransformer(
        self.model_name,
        device="cpu",
      )

    def encode_text(self, text: str) -> list[float]:
        """Convert a single text into a normalized embedding."""

        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        vector = self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return vector.tolist()

    def encode_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Convert multiple texts into embeddings."""

        if not texts:
            return []

        if any(not text or not text.strip() for text in texts):
            raise ValueError(
                "Input texts cannot contain empty values."
            )

        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        return vectors.tolist()


_embedding_model = None


def get_embedding_model() -> EmbeddingModel:
    global _embedding_model

    if _embedding_model is None:
        _embedding_model = EmbeddingModel()

    return _embedding_model
