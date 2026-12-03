
import json
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.qa import get_qa_engine

from app.rag.answer_evaluation import (
    evaluate_answer_case,
    evaluate_answer_dataset,
)


def main():

    dataset_path = (
        ROOT / "data" / "answer_evaluation_set.json"
    )

    with dataset_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        cases = json.load(file)

    qa_engine = get_qa_engine()

    evaluation_results = []

    for case in cases:

        print(
            f"\nEvaluating: {case['id']}",
            flush=True,
        )

        answer_result = qa_engine.answer(
            case["question"]
        )

        result = evaluate_answer_case(
            answer_result=answer_result,
            evaluation_case=case,
        )

        evaluation_results.append(result)

        print(
            json.dumps(
                {
                    "question": case["question"],
                    "answer": answer_result["answer"],
                    "sources": answer_result["sources"],
                    "evaluation": result,
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )

    report = evaluate_answer_dataset(
        evaluation_results
    )

    print("\n" + "=" * 50)
    print("FINAL ANSWER EVALUATION REPORT")
    print("=" * 50)

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )
    )

    report_path = ROOT / "data" / "answer_evaluation_report.json"

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"\nReport saved to: {report_path}"
    )


if __name__ == "__main__":
    main()
