
import pandas as pd
import re
from pathlib import Path

# ==========================================
# 1. Load Original Dataset
# ==========================================

input_path = Path("data/raw/ascat_original.csv")

df = pd.read_csv(input_path)

print("Original Dataset Shape:", df.shape)


# ==========================================
# 2. Basic Text Cleaning
# ==========================================

def clean_text(text):
    if pd.isna(text):
        return ""

    # Convert to string
    text = str(text)

    # Remove extra whitespace and newlines
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing spaces
    text = text.strip()

    return text


df["arabic_abstract"] = df["arabic_abstract"].apply(clean_text)
df["original_abstract"] = df["original_abstract"].apply(clean_text)


# ==========================================
# 3. Remove Empty Records
# ==========================================

df = df[
    (df["arabic_abstract"] != "") &
    (df["original_abstract"] != "")
].copy()

# Remove duplicate bilingual pairs
df = df.drop_duplicates(
    subset=["arabic_abstract", "original_abstract"]
).copy()

df = df.reset_index(drop=True)


# ==========================================
# 4. Convert Pairs into Documents
# ==========================================

documents = []

for index, row in df.iterrows():

    pair_id = index + 1

    arabic_id = f"AR-{pair_id:04d}"
    english_id = f"EN-{pair_id:04d}"

    # Arabic Document
    documents.append({
        "doc_id": arabic_id,
        "pair_id": pair_id,
        "paired_doc_id": english_id,
        "language": "Arabic",
        "text": row["arabic_abstract"]
    })

    # English Document
    documents.append({
        "doc_id": english_id,
        "pair_id": pair_id,
        "paired_doc_id": arabic_id,
        "language": "English",
        "text": row["original_abstract"]
    })


# ==========================================
# 5. Create Processed DataFrame
# ==========================================

processed_df = pd.DataFrame(documents)


# ==========================================
# 6. Basic Validation
# ==========================================

print("\n========== DATA VALIDATION ==========")

print("Total Documents:", len(processed_df))

print("\nDocuments by Language:")
print(processed_df["language"].value_counts())

print("\nMissing Values:")
print(processed_df.isnull().sum())

print("\nDuplicate Document IDs:")
print(processed_df["doc_id"].duplicated().sum())

print("\nShort Documents (less than 10 words):")

word_counts = processed_df["text"].str.split().str.len()

print((word_counts < 10).sum())


# ==========================================
# 7. Save Processed Dataset
# ==========================================

output_path = Path("data/processed/research_papers.csv")

output_path.parent.mkdir(parents=True, exist_ok=True)

processed_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n====================================")
print("Dataset Prepared Successfully!")
print("Saved to:", output_path)
print("Final Shape:", processed_df.shape)
print("====================================")
