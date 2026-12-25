import pandas as pd


def precision(retrieved_docs, relevant_docs):
    """Calculate standard Precision."""
    if not retrieved_docs:
        return 0.0

    relevant_retrieved = set(retrieved_docs) & set(relevant_docs)
    return len(relevant_retrieved) / len(retrieved_docs)


def recall(retrieved_docs, relevant_docs):
    """Calculate Recall."""
    if not relevant_docs:
        return None

    relevant_retrieved = set(retrieved_docs) & set(relevant_docs)
    return len(relevant_retrieved) / len(relevant_docs)


def f1_score(p, r):
    """Calculate F1-score; return None if it cannot be calculated."""
    if p is None or r is None:
        return None

    if p + r == 0:
        return 0.0

    return 2 * p * r / (p + r)


def precision_at_k(retrieved_docs, relevant_docs, k):
    """Calculate Precision@K."""
    if k <= 0:
        raise ValueError("k must be greater than zero")

    top_k_docs = retrieved_docs[:k]
    relevant_retrieved = set(top_k_docs) & set(relevant_docs)

    return len(relevant_retrieved) / k


def evaluate_search_engine(search_engine, judgments_df, k=5):
    """Evaluate a search engine using the available relevance judgments.

    Precision in this evaluation is Judged Precision: unjudged retrieved
    documents are excluded from its denominator. Recall is calculated only
    when at least one relevant document is present in the judgments.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    results = []

    grouped_judgments = judgments_df.groupby(["query", "language"])

    for (query, language), group in grouped_judgments:
        # Documents with available relevance judgments
        judged_docs = set(group["doc_id"])

        # Documents marked as relevant
        relevant_docs = set(
            group.loc[group["relevance"] == 1, "doc_id"]
        )

        # Retrieve documents from the search engine
        search_results = search_engine.search(
            query=query,
            language=language,
            top_k=k
        )

        retrieved_docs = search_results["doc_id"].tolist()

        # Keep only retrieved documents that have been judged
        judged_retrieved = [
            doc_id
            for doc_id in retrieved_docs
            if doc_id in judged_docs
        ]

        # Relevant documents among retrieved and judged documents
        relevant_retrieved = [
            doc_id
            for doc_id in judged_retrieved
            if doc_id in relevant_docs
        ]

        # Judged Precision: unjudged results are excluded from the denominator
        judged_p = (
            len(relevant_retrieved) / len(judged_retrieved)
            if judged_retrieved
            else 0.0
        )

        # Recall based on the known relevant documents
        r = (
            len(relevant_retrieved) / len(relevant_docs)
            if relevant_docs
            else None
        )

        # F1-score is undefined when Recall is undefined
        f1 = f1_score(judged_p, r)

        results.append({
            "query": query,
            "language": language,
            "retrieved_count": len(retrieved_docs),
            "judged_retrieved_count": len(judged_retrieved),
            "relevant_count": len(relevant_docs),
            "relevant_retrieved_count": len(relevant_retrieved),
            "judged_precision": judged_p,
            "recall": r,
            "f1_score": f1,
            f"judged_precision@{k}": judged_p
        })

    return pd.DataFrame(results)
