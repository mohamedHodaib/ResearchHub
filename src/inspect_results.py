
import pandas as pd

from src.search_engine import SearchEngine


QUERIES = [
    ("Machine Learning", "English"),
    ("Artificial Intelligence", "English"),
    ("الذكاء الاصطناعي", "Arabic"),
    ("التعلم الآلي", "Arabic")
]


def main():

    df = pd.read_csv("data/processed/research_papers.csv")

    engine = SearchEngine(df)

    for query, language in QUERIES:

        print("\n" + "=" * 80)
        print(f"Query: {query}")
        print(f"Language: {language}")
        print("=" * 80)

        results = engine.search(
            query=query,
            language=language,
            top_k=10
        )

        if results.empty:
            print("No results found.")
            continue

        for rank, (_, row) in enumerate(
            results.iterrows(), start=1
        ):

            print(f"\nRank: {rank}")
            print(f"Document ID: {row['doc_id']}")
            print(
                f"Similarity: {row['similarity_score']:.4f}"
            )
            print(f"Abstract:\n{row['text']}")
            print("-" * 80)


if __name__ == "__main__":
    main()
