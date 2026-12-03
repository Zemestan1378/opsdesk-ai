
from pathlib import Path

from app.core.config import get_settings
from app.rag.loader import load_document
from app.rag.chunker import chunk_documents
from app.rag.embeddings import get_embedding_model
from app.rag.vector_store import get_vector_store


class DocumentPipeline:

    def __init__(self):
        self.settings = get_settings()
        self.embedding_model = get_embedding_model()
        self.vector_store = get_vector_store()

    def ingest_file(self, file_path: str) -> dict:
        """
        Load, chunk, embed, and store a knowledge base document.
        """

        path = Path(file_path).resolve()
        knowledge_base = self.settings.knowledge_base_path.resolve()

        # Ensure the document belongs to the knowledge base.
        try:
            relative_path = path.relative_to(knowledge_base)
        except ValueError as error:
            raise ValueError(
                "Document must be inside the knowledge base directory."
            ) from error

        if not path.is_file():
            raise FileNotFoundError(
                f"Document not found: {path}"
            )

        # Step 1: Extract document text.
        documents = load_document(str(path))

        # Use relative paths as source identifiers.
        source_name = relative_path.as_posix()

        for document in documents:
            document["metadata"]["source"] = source_name

        if not documents:
            return {
                "filename": source_name,
                "pages": 0,
                "chunks": 0,
                "status": "empty",
            }

        # Step 2: Split documents into chunks.
        chunks = chunk_documents(
            documents=documents,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )

        if not chunks:
            return {
                "filename": source_name,
                "pages": len(documents),
                "chunks": 0,
                "status": "empty",
            }

        # Step 3: Generate embeddings.
        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = self.embedding_model.encode_texts(texts)

        # Step 4: Store chunks and embeddings.
        self.vector_store.add_chunks(
            chunks=chunks,
            embeddings=embeddings,
        )

        return {
            "filename": source_name,
            "pages": len(documents),
            "chunks": len(chunks),
            "status": "success",
        }

    def ingest_directory(self) -> dict:
        """
        Ingest all supported documents from the knowledge base.
        """

        root = self.settings.knowledge_base_path
        root.mkdir(parents=True, exist_ok=True)

        supported_extensions = {
            ".pdf",
            ".txt",
            ".md",
        }

        files = sorted(
            file_path
            for file_path in root.rglob("*")
            if file_path.is_file()
            and file_path.suffix.lower() in supported_extensions
        )

        results = []
        errors = []

        for file_path in files:
            try:
                result = self.ingest_file(str(file_path))
                results.append(result)

            except Exception as error:
                errors.append({
                    "filename": file_path.name,
                    "error": str(error),
                })

        return {
            "files_found": len(files),
            "files_processed": len(results),
            "total_chunks": sum(
                item["chunks"] for item in results
            ),
            "results": results,
            "errors": errors,
        }


_pipeline = None


def get_document_pipeline() -> DocumentPipeline:
    global _pipeline

    if _pipeline is None:
        _pipeline = DocumentPipeline()

    return _pipeline
