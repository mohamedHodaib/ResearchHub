
import pandas as pd

df = pd.read_csv("data/processed/research_papers.csv")

keywords = {
    "English": [
        "machine learning",
        "artificial intelligence",
        "deep learning",
        "neural network",
        "supervised learning",
        "classification algorithm"
    ],
    "Arabic": [
        "التعلم الآلي",
        "تعلم الآلة",
        "الذكاء الاصطناعي",
        "التعلم العميق",
        "الشبكات العصبية"
    ]
}

for language, terms in keywords.items():

    language_df = df[df["language"] == language]

    print("\n" + "=" * 60)
    print(f"Searching in {language} documents")
    print("=" * 60)

    for term in terms:

        matches = language_df[
            language_df["text"].str.contains(
                term,
                case=False,
                na=False,
                regex=False
            )
        ]

        print(f"\nKeyword: {term}")
        print(f"Matches: {len(matches)}")

        for _, row in matches.head(3).iterrows():
            print(f"\nDocument ID: {row['doc_id']}")
            print(row["text"][:500])
