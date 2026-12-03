
def evaluate_answer_case(
    answer_result: dict,
    evaluation_case: dict,
) -> dict:
    """
    Evaluate an AI-generated answer using:

    - Expected source retrieval
    - Citation presence
    - Required fact coverage

    This is a deterministic evaluation proxy.
    It does not independently prove semantic faithfulness.
    """

    answer = answer_result.get("answer", "")

    if not isinstance(answer, str):
        answer = ""

    normalized_answer = answer.lower()

    expected_sources = set(
        evaluation_case["expected_sources"]
    )

    retrieved_sources = {
        str(source.get("filename", "")).lower()
        for source in answer_result.get("sources", [])
    }

    # Check whether the expected source was retrieved.
    expected_source_retrieved = any(
        source.lower() in retrieved_sources
        for source in expected_sources
    )

    # Check whether the answer explicitly cites the source.
    expected_source_cited = any(
        source.lower() in normalized_answer
        for source in expected_sources
    )

    # Check required facts.
    fact_groups = evaluation_case.get(
        "required_fact_groups", []
    )

    matched_groups = []

    for group in fact_groups:

        matched = any(
            phrase.lower() in normalized_answer
            for phrase in group
        )

        matched_groups.append(matched)

    total_facts = len(matched_groups)

    matched_facts = sum(matched_groups)

    fact_coverage = (
        matched_facts / total_facts
        if total_facts
        else 1.0
    )

    # Basic evaluation rule.
    case_passed = (
        bool(answer.strip())
        and expected_source_retrieved
        and expected_source_cited
        and fact_coverage >= 0.75
    )

    return {
        "case_id": evaluation_case["id"],
        "answer_non_empty": bool(answer.strip()),
        "expected_source_retrieved": expected_source_retrieved,
        "expected_source_cited": expected_source_cited,
        "matched_facts": matched_facts,
        "total_facts": total_facts,
        "fact_coverage": round(fact_coverage, 4),
        "passed": case_passed,
    }


def evaluate_answer_dataset(
    evaluation_results: list[dict],
) -> dict:
    """Calculate aggregate answer evaluation metrics."""

    if not evaluation_results:
        raise ValueError(
            "Evaluation results cannot be empty."
        )

    total = len(evaluation_results)

    source_hits = sum(
        item["expected_source_retrieved"]
        for item in evaluation_results
    )

    citation_hits = sum(
        item["expected_source_cited"]
        for item in evaluation_results
    )

    total_facts = sum(
        item["total_facts"]
        for item in evaluation_results
    )

    matched_facts = sum(
        item["matched_facts"]
        for item in evaluation_results
    )

    passed_cases = sum(
        item["passed"]
        for item in evaluation_results
    )

    return {
        "total_cases": total,

        "source_retrieval_accuracy": round(
            source_hits / total, 4
        ),

        "citation_accuracy": round(
            citation_hits / total, 4
        ),

        "required_fact_coverage": round(
            matched_facts / total_facts
            if total_facts else 0.0,
            4,
        ),

        "case_pass_rate": round(
            passed_cases / total, 4
        ),

        "results": evaluation_results,
    }
