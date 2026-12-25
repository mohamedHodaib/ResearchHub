
import pandas as pd

from src.search_engine import SearchEngine
from src.semantic_search import SemanticSearchEngine
from src.evaluation import evaluate_search_engine


def display_search_results(engine, engine_name, queries, top_k=10):
    print("\n" + "=" * 80)
    print(f"{engine_name} - TOP {top_k} SEARCH RESULTS")
    print("=" * 80)

    for query, language in queries:
        print(f"\nQUERY: {query} ({language})")
        print("-" * 80)

        results = engine.search(
            query=query,
            language=language,
            top_k=top_k
        )

        if results.empty:
            print("No results found.")
            continue

        for rank, (_, row) in enumerate(results.iterrows(), start=1):
            print(f"\nRank: {rank}")
            print(f"Document ID: {row['doc_id']}")
            print(f"Score: {row['similarity_score']:.4f}")
            print(f"Abstract: {row['text'][:500]}")
            print("-" * 80)


def main():
    # Load dataset and relevance judgments
    df = pd.read_csv("data/processed/research_papers.csv")

    judgments_df = pd.read_csv(
        "data/processed/relevance_judgments.csv"
    )

    queries = [
        ("Machine Learning", "English"),
        ("Artificial Intelligence", "English"),
        ("التعلم الآلي", "Arabic"),
        ("الذكاء الاصطناعي", "Arabic")
    ]

    # Build search engines
    print("Building TF-IDF Search Engine...")
    tfidf_engine = SearchEngine(df)

    print("\nBuilding Semantic Search Engine...")
    semantic_engine = SemanticSearchEngine(df)

    # Display top search results
    display_search_results(
        tfidf_engine,
        "TF-IDF",
        queries,
        top_k=10
    )

    display_search_results(
        semantic_engine,
        "SEMANTIC SEARCH",
        queries,
        top_k=10
    )

    # Evaluate both search engines
    print("\nEvaluating TF-IDF Search...")
    tfidf_results = evaluate_search_engine(
        tfidf_engine,
        judgments_df,
        k=5
    )

    print("\nEvaluating Semantic Search...")
    semantic_results = evaluate_search_engine(
        semantic_engine,
        judgments_df,
        k=5
    )

    # Display evaluation results
    print("\n" + "=" * 80)
    print("TF-IDF EVALUATION")
    print("=" * 80)
    print(tfidf_results.to_string(index=False))

    print("\n" + "=" * 80)
    print("SEMANTIC SEARCH EVALUATION")
    print("=" * 80)
    print(semantic_results.to_string(index=False))

    # Save evaluation results
    tfidf_results.to_csv(
        "data/processed/tfidf_evaluation.csv",
        index=False
    )

    semantic_results.to_csv(
        "data/processed/semantic_evaluation.csv",
        index=False
    )

    print("\nEvaluation results saved successfully!")


if __name__ == "__main__":
    main()
