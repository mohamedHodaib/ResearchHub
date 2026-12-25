
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import preprocess_document


class BilingualTfidfModel:

    def __init__(self):
        self.vectorizers = {
            "Arabic": TfidfVectorizer(
                tokenizer=str.split,
                preprocessor=None,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 2)
            ),
            "English": TfidfVectorizer(
                tokenizer=str.split,
                preprocessor=None,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 2)
            )
        }

        self.tfidf_matrices = {}
        self.document_ids = {}

    def fit(self, df):

        for language in ["Arabic", "English"]:

            language_df = df[df["language"] == language]

            processed_texts = [
                " ".join(
                    preprocess_document(text, language)
                )
                for text in language_df["text"]
            ]

            vectorizer = self.vectorizers[language]

            matrix = vectorizer.fit_transform(processed_texts)

            self.tfidf_matrices[language] = matrix

            self.document_ids[language] = (
                language_df["doc_id"].tolist()
            )

    def get_feature_names(self, language):
        return self.vectorizers[language].get_feature_names_out()

    def get_matrix(self, language):
        return self.tfidf_matrices[language]


if __name__ == "__main__":

    df = pd.read_csv("data/processed/research_papers.csv")

    model = BilingualTfidfModel()
    model.fit(df)

    for language in ["Arabic", "English"]:

        matrix = model.get_matrix(language)

        print(f"\n{language} TF-IDF Statistics:")
        print("Documents:", matrix.shape[0])
        print("Unique Terms:", matrix.shape[1])
        print("Matrix Shape:", matrix.shape)

    print("\nTF-IDF Model built successfully!")
