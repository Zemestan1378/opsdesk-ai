
from pathlib import Path

from pypdf import PdfReader


def load_pdf(file_path: str) -> list[dict]:
    """Extract text from each page of a PDF document."""

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("The provided file is not a PDF.")

    reader = PdfReader(str(path))

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            documents.append({
                "text": text.strip(),
                "metadata": {
                    "source": path.name,
                    "page": page_number,
                    "file_type": "pdf",
                },
            })

    return documents


def load_text_file(file_path: str) -> list[dict]:
    """Load a TXT or Markdown document."""

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()

    if extension not in [".txt", ".md"]:
        raise ValueError("Only TXT and Markdown files are supported.")

    text = path.read_text(encoding="utf-8-sig").strip()

    if not text:
        return []

    return [{
        "text": text,
        "metadata": {
            "source": path.name,
            "page": 1,
            "file_type": extension.lstrip("."),
        },
    }]


def load_document(file_path: str) -> list[dict]:
    """Load a supported document based on its extension."""

    path = Path(file_path)

    extension = path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    if extension in [".txt", ".md"]:
        return load_text_file(file_path)

    raise ValueError(
        f"Unsupported document format: {extension}"
    )
