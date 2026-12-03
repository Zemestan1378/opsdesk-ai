
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.retriever import get_retriever


def main():
    dataset_path = ROOT / "data" / "evaluation_set.json"

    with dataset_path.open("r", encoding="utf-8") as file:
        cases = json.load(file)

    retriever = get_retriever()
    misses = []

    for case in cases:
        results = retriever.search(
            query=case["query"],
            top_k=3,
        )

        expected = set(case["relevant_sources"])

        retrieved = [
            item["metadata"].get("source", "unknown")
            for item in results
        ]

        if not expected.intersection(retrieved):
            misses.append({
                "query": case["query"],
                "expected": sorted(expected),
                "retrieved": [
                    {
                        "source": item["metadata"].get("source"),
                        "distance": round(item["distance"], 4),
                    }
                    for item in results
                ],
            })

    print(f"TOTAL MISSES: {len(misses)}")

    for index, miss in enumerate(misses, start=1):
        print(f"\nFAILED QUERY {index}")
        print("QUESTION:", miss["query"])
        print("EXPECTED:", miss["expected"])
        print("RETRIEVED:", miss["retrieved"])

    if not misses:
        print("All evaluation queries were successful.")


if __name__ == "__main__":
    main()
