
def chunk_text(
    text: str,
    chunk_size: int = 700,
    overlap: int = 100,
) -> list[str]:
    """
    Split text into overlapping chunks.
    Prefer whitespace boundaries to avoid cutting words.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Try to end at a whitespace boundary.
        if end < len(text):
            boundary = max(
                text.rfind(" ", start, end),
                text.rfind("\n", start, end),
                text.rfind("\t", start, end),
            )

            # Avoid creating excessively small chunks.
            if boundary > start + int(chunk_size * 0.7):
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        next_start = end - overlap

        if next_start <= start:
            raise RuntimeError("Chunking failed to advance.")

        start = next_start

    return chunks


def chunk_documents(
    documents: list[dict],
    chunk_size: int = 700,
    overlap: int = 100,
) -> list[dict]:
    """
    Split loaded documents while preserving their metadata.
    """

    all_chunks = []

    for document in documents:
        text = document["text"]
        metadata = document["metadata"]

        text_chunks = chunk_text(
            text=text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for index, chunk in enumerate(text_chunks):
            all_chunks.append({
                "text": chunk,
                "metadata": {
                    **metadata,
                    "chunk_index": index,
                },
            })

    return all_chunks
