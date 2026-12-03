
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.vector_store import get_vector_store
from app.rag.retriever import get_retriever


def main():
    store = get_vector_store()

    result = store.collection.get(
        where={"source": "network_troubleshooting.md"},
        include=["documents", "metadatas"],
    )

    print("NETWORK CHUNKS:", len(result["ids"]))

    for index, (text, metadata) in enumerate(
        zip(result["documents"], result["metadatas"]),
        start=1,
    ):
        print(f"\nCHUNK {index}")
        print("Metadata:", metadata)
        print("Contains DNS:", "DNS" in text.upper())
        print("Text:", text[:300])

    print("\nTOP 8 SEARCH RESULTS:")

    retriever = get_retriever()

    results = retriever.search(
        "Websites cannot be reached because of DNS resolution problems",
        top_k=8,
    )

    for rank, item in enumerate(results, start=1):
        print(
            f"{rank}. "
            f"Source: {item['metadata'].get('source')} | "
            f"Distance: {item['distance']:.4f} | "
            f"Text: {item['text'][:120]}"
        )


if __name__ == "__main__":
    main()
