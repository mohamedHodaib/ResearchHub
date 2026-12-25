
import pandas as pd
from pathlib import Path

# Load the original dataset
dataset_path = Path("data/raw/ascat_original.csv")
df = pd.read_csv(dataset_path)

print("=" * 50)
print("1. DATASET OVERVIEW")
print("=" * 50)

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

# Missing values
print("\n" + "=" * 50)
print("2. MISSING VALUES")
print("=" * 50)

print(df.isnull().sum())

# Duplicate records
print("\n" + "=" * 50)
print("3. DUPLICATE RECORDS")
print("=" * 50)

print(
    "Duplicate bilingual pairs:",
    df.duplicated(
        subset=["arabic_abstract", "original_abstract"]
    ).sum()
)

# Text length statistics
print("\n" + "=" * 50)
print("4. TEXT LENGTH STATISTICS")
print("=" * 50)

for column in ["arabic_abstract", "original_abstract"]:

    word_counts = df[column].dropna().astype(str).str.split().str.len()

    print(f"\n{column}:")
    print("Average words:", round(word_counts.mean(), 2))
    print("Minimum words:", word_counts.min())
    print("Maximum words:", word_counts.max())

# Display sample records
print("\n" + "=" * 50)
print("5. SAMPLE RECORDS")
print("=" * 50)

for index, row in df.head(3).iterrows():

    print(f"\nRecord {index + 1}")

    print("\nArabic Abstract:")
    print(str(row["arabic_abstract"])[:500])

    print("\nOriginal Abstract:")
    print(str(row["original_abstract"])[:500])

    print("-" * 50)
