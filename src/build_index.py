
import pandas as pd

from src.preprocessing import preprocess_document
from src.inverted_index import BilingualInvertedIndex


def build_index():
    df = pd.read_csv("data/processed/research_papers.csv")

    bilingual_index = BilingualInvertedIndex()

    for _, row in df.iterrows():
        doc_id = row["doc_id"]
        language = row["language"]
        text = row["text"]

        tokens = preprocess_document(text, language)

        bilingual_index.add_document(
            doc_id,
            language,
            tokens
        )

    return bilingual_index


if __name__ == "__main__":
    index = build_index()

    print("Inverted Index built successfully!")

    for language in ["Arabic", "English"]:
        language_index = index.get_index(language)

        print(f"\n{language} Statistics:")
        print("Unique Terms:", len(language_index))

    # Test search
    print("\nEnglish Search Test:")
    results = index.search("research", "English")
    print("Matching Documents:", len(results))
    print("Document IDs:", list(results)[:10])
