"""
clean_reviews_data.py

Step 1 of 2 for this dataset. Run this first.

Cleans the raw flipkart_product.csv (ProductName, Price, Rate, Review,
Summary) and aggregates the ~190,000 review rows down to one record per
unique product, keeping a sample of REAL review text for genuine
summarization in step 2.

Usage:
    python clean_reviews_data.py "path\\to\\flipkart_product.csv" cleaned_products.json
"""

import sys
import re
import json
import pandas as pd


def fix_mojibake(text: str) -> str:
    """
    Cleans up common encoding-corruption artifacts found in this dataset
    (double-encoded UTF-8 read as Latin-1). Strips corrupted emoji/symbol
    sequences that resulted from the same encoding issue, keeping the
    actual English review content intact.

    NOTE: this strips non-ASCII characters entirely, which means any
    genuinely non-English review text would also be removed. Given this
    dataset is overwhelmingly English-language reviews with emoji/symbol
    corruption, that's an acceptable tradeoff here — worth noting as a
    known limitation if you ever use a dataset with real multilingual text.
    """
    if not isinstance(text, str):
        return ""
    replacements = {
        "Â Â": " ",
        "Â": "",
        "?ÿ?ÿ": " ",
        "?ÿ": " ",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)

    # Strip anything outside printable ASCII (removes corrupted emoji bytes,
    # stray symbols, control characters left over from the encoding issue)
    text = re.sub(r"[^\x20-\x7E]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_price(value) -> float:
    if pd.isna(value):
        return None
    text = str(value).replace(",", "")
    # Strip anything that isn't a digit or decimal point (handles ₹ symbol
    # mangled by encoding into things like "??")
    digits = re.sub(r"[^\d.]", "", text)
    try:
        return float(digits) if digits else None
    except ValueError:
        return None


def main():
    if len(sys.argv) < 3:
        print('Usage: python clean_reviews_data.py "path\\to\\flipkart_product.csv" cleaned_products.json')
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    print("Reading CSV (this file is large, may take a moment)...")
    df = pd.read_csv(input_path, encoding="latin1")

    # Drop the handful of malformed rows where Rate isn't a real 1-5 value
    df = df[df["Rate"].astype(str).str.match(r"^[1-5]$", na=False)]
    df["Rate"] = df["Rate"].astype(int)

    df["ProductName"] = df["ProductName"].apply(fix_mojibake)
    df["Summary"] = df["Summary"].fillna("").apply(fix_mojibake)
    df = df[df["ProductName"].str.len() > 0]

    print(f"Cleaned rows: {len(df)}")
    print(f"Unique products: {df['ProductName'].nunique()}")

    grouped = []
    for name, group in df.groupby("ProductName"):
        price = None
        for p in group["Price"]:
            price = clean_price(p)
            if price is not None:
                break
        if price is None:
            continue

        avg_rating = round(group["Rate"].mean(), 1)
        review_count = len(group)

        # Sample a mix of real review texts: prioritize longer, more
        # substantive reviews, cap at 8 so the later LLM summarization
        # prompt stays a reasonable size.
        real_reviews = (
            group["Summary"]
            .dropna()
            .loc[lambda s: s.str.len() > 25]  # skip near-empty / spam-only reviews
            .drop_duplicates()
            .sort_values(key=lambda s: s.str.len(), ascending=False)
            .head(8)
            .tolist()
        )

        if not real_reviews:
            continue  # skip products with no usable review text

        grouped.append({
            "title": name,
            "price": price,
            "avg_rating": avg_rating,
            "review_count": review_count,
            "sample_reviews": real_reviews,
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(grouped, f, indent=2, ensure_ascii=False)

    print(f"\nDone. {len(grouped)} unique products with real reviews written to {output_path}")
    print("Next step: run classify_and_summarize.py on this file.")


if __name__ == "__main__":
    main()
