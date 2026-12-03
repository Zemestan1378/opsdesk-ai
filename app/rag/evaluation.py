
def evaluate_retrieval(
    retriever,
    evaluation_cases: list[dict],
    k: int = 4,
) -> dict:
    """
    Evaluate document retrieval using:

    - Hit Rate@K
    - Mean Reciprocal Rank@K (MRR)

    Evaluation is performed at document-source level.
    """

    if not evaluation_cases:
        raise ValueError(
            "Evaluation dataset cannot be empty."
        )

    if k <= 0:
        raise ValueError(
            "K must be greater than zero."
        )

    total_hits = 0
    total_reciprocal_rank = 0.0

    query_results = []

    for case in evaluation_cases:

        query = case.get("query")
        relevant_sources = case.get("relevant_sources")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Every case needs a valid query.")

        if (
            not isinstance(relevant_sources, list)
            or not relevant_sources
            or not all(
                isinstance(source, str) and source.strip()
                for source in relevant_sources
            )
        ):
            raise ValueError(
                "Every case needs at least one valid relevant source."
            )

        # Retrieve top-K results.
        results = retriever.search(
            query=query,
            top_k=k,
        )

        # Collect unique source names in ranking order.
        retrieved_sources = []
        seen_sources = set()

        for result in results:

            source = result.get(
                "metadata", {}
            ).get("source")

            if source and source not in seen_sources:
                retrieved_sources.append(source)
                seen_sources.add(source)

        relevant_set = set(relevant_sources)

        # Find the first relevant source rank.
        first_relevant_rank = next(
            (
                rank
                for rank, source in enumerate(
                    retrieved_sources,
                    start=1,
                )
                if source in relevant_set
            ),
            None,
        )

        # Calculate Hit Rate and Reciprocal Rank.
        hit = first_relevant_rank is not None

        reciprocal_rank = (
            1.0 / first_relevant_rank
            if hit
            else 0.0
        )

        if hit:
            total_hits += 1

        total_reciprocal_rank += reciprocal_rank

        query_results.append({
            "query": query,
            "retrieved_sources": retrieved_sources,
            "first_relevant_rank": first_relevant_rank,
            "hit_at_k": hit,
            "reciprocal_rank_at_k": round(
                reciprocal_rank, 4
            ),
        })

    total_queries = len(evaluation_cases)

    hit_rate = total_hits / total_queries

    mrr = total_reciprocal_rank / total_queries

    return {
        "queries_evaluated": total_queries,
        "k": k,
        "hit_rate_at_k": round(hit_rate, 4),
        "mrr_at_k": round(mrr, 4),
        "query_results": query_results,
    }
