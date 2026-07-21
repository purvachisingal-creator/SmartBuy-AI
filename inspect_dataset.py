"""
inspect_dataset.py

Run this once, pointing at whatever CSV you downloaded from Kaggle, to see
its actual column names and a few sample rows. This tells us exactly how
to write the real conversion script — different Kaggle datasets use very
different column names, so guessing wastes time.

Install (if not already):
    pip install pandas

Usage:
    python inspect_dataset.py path/to/downloaded_file.csv
"""

import sys
import pandas as pd

if len(sys.argv) < 2:
    print("Usage: python inspect_dataset.py path/to/your_downloaded_file.csv")
    sys.exit(1)

path = sys.argv[1]

# Try common encodings in order — Kaggle CSVs are often not plain UTF-8.
encodings_to_try = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
df = None
used_encoding = None

for enc in encodings_to_try:
    try:
        df = pd.read_csv(path, nrows=5, encoding=enc)
        used_encoding = enc
        break
    except UnicodeDecodeError:
        continue

if df is None:
    print("Could not read this file with any common encoding. Please check the file.")
    sys.exit(1)

print(f"(Successfully read using encoding: {used_encoding})\n")

print("=" * 60)
print("COLUMN NAMES:")
print("=" * 60)
for col in df.columns:
    print(f" - {col}")

print("\n" + "=" * 60)
print("FIRST 3 ROWS (raw):")
print("=" * 60)
print(df.head(3).to_string())

print("\n" + "=" * 60)
print("TOTAL ROW COUNT (this may take a moment on large files):")
print("=" * 60)
full_df = pd.read_csv(path, encoding=used_encoding)
print(f"Total rows: {len(full_df)}")

if "category" in [c.lower() for c in full_df.columns]:
    cat_col = [c for c in full_df.columns if c.lower() == "category"][0]
    print(f"\nUnique categories found in '{cat_col}' column: {full_df[cat_col].nunique()}")
    print("Sample category values:")
    print(full_df[cat_col].dropna().unique()[:20])
