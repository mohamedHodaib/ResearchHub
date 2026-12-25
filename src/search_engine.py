
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import preprocess_document
from src.tfidf_model import BilingualTfidfModel


class SearchEngine:

    def __init__(self, df):
        self.df = df.reset_index(drop=True)

        self.tfidf_model = BilingualTfidfModel()
        self.tfidf_model.fit(self.df)

    def search(self, query, language, top_k=5):

        if language not in ["Arabic", "English"]:
            raise ValueError("Unsupported language")

        query_tokens = preprocess_document(query, language)

        if not query_tokens:
            return self.df.iloc[0:0].copy()

        processed_query = " ".join(query_tokens)

        vectorizer = self.tfidf_model.vectorizers[language]

        query_vector = vectorizer.transform([processed_query])

        document_matrix = self.tfidf_model.get_matrix(language)

        similarity_scores = cosine_similarity(
            query_vector,
            document_matrix
        ).flatten()

        language_df = self.df[
            self.df["language"] == language
        ].copy()

        language_df["similarity_score"] = similarity_scores

        results = language_df[
            language_df["similarity_score"] > 0
        ]

        results = results.sort_values(
            by="similarity_score",
            ascending=False
        )

        return results.head(top_k)



if __name__ == "__main__":

    df = pd.read_csv("data/processed/research_papers.csv")

    engine = SearchEngine(df)

    query = "الذكاء الاصطناعي"

    results = engine.search(
        query=query,
        language="Arabic",
        top_k=5
    )

    print(f"\nSearch Query: {query}")
    print("\nTop Search Results:\n")

    for _, row in results.iterrows():
        print("Document ID:", row["doc_id"])
        print("Similarity:", round(row["similarity_score"], 4))
        print("Abstract:", row["text"][:300])
        print("-" * 60)
