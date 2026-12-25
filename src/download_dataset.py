
from datasets import load_dataset
import pandas as pd
from pathlib import Path

# Load the bilingual academic abstracts dataset
dataset = load_dataset(
    "NAMAA-Space/ASCAT-Arabic-Scientific-Translation",
    split="train"
)

# Convert to Pandas DataFrame
df = dataset.to_pandas()

print("Dataset shape:", df.shape)
print("Available columns:", df.columns.tolist())

# Keep only the two abstract columns
df = df[["arabic_abstract", "original_abstract"]]

# Remove empty records
df = df.dropna(
    subset=["arabic_abstract", "original_abstract"]
)

# Save original bilingual dataset
output_path = Path("data/raw/ascat_original.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nDataset downloaded successfully!")
print("Number of bilingual pairs:", len(df))
print("Saved to:", output_path)
