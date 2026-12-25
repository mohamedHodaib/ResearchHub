
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class SemanticSearchEngine:

    def __init__(self, df):
        self.df = df.reset_index(drop=True)

        self.model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        self.document_embeddings = {}

        self._build_embeddings()

    def _build_embeddings(self):

        for language in ["Arabic", "English"]:

            language_df = self.df[
                self.df["language"] == language
            ]

            texts = language_df["text"].tolist()

            embeddings = self.model.encode(
                texts,
                show_progress_bar=True,
                convert_to_numpy=True
            )

            self.document_embeddings[language] = embeddings

    def search(self, query, language, top_k=5):

        if language not in ["Arabic", "English"]:
            raise ValueError("Unsupported language")

        language_df = self.df[
            self.df["language"] == language
        ].copy()

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True
        )

        document_embeddings = self.document_embeddings[language]

        scores = cosine_similarity(
            query_embedding,
            document_embeddings
        ).flatten()

        language_df["similarity_score"] = scores

        results = language_df.sort_values(
            by="similarity_score",
            ascending=False
        )

        return results.head(top_k)


if __name__ == "__main__":

    df = pd.read_csv(
        "data/processed/research_papers.csv"
    )

    search_engine = SemanticSearchEngine(df)

    queries = [
        ("Machine Learning", "English"),
        ("Artificial Intelligence", "English"),
        ("التعلم الآلي", "Arabic"),
        ("الذكاء الاصطناعي", "Arabic")
    ]

    for query, language in queries:

        print(f"\nQuery: {query} ({language})")
        print("-" * 60)

        results = search_engine.search(
            query,
            language,
            top_k=5
        )

        for _, row in results.iterrows():
            print(f"\nDocument ID: {row['doc_id']}")
            print(f"Score: {row['similarity_score']:.4f}")
            print(f"Abstract: {row['text']}")
            print("-" * 80)