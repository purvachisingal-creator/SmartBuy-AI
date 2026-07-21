"""
classify_and_summarize.py

Step 2 of 2. Run this AFTER clean_reviews_data.py.

Two jobs, both using your Groq connection:
  1. Classify all unique products into clean category names (batched calls,
     cheap — a few dozen calls total, not one per product).
  2. For a capped number of products (to keep runtime and free-tier rate
     limits reasonable), generate a REAL review summary from the actual
     sample review text — genuine summarization, not fabrication, since
     this dataset has real customer review text.

Writes output in the exact schema your pipeline already expects:
  id, category, title, price, specs, reviews_summary

Usage:
    python classify_and_summarize.py cleaned_products.json final_products.json [max_products]

    max_products (optional, default 150): caps how many products get full
    LLM summarization, to keep runtime reasonable on the free tier. Products
    are prioritized by review_count (more-reviewed = more reliable signal).
"""

import sys
import json
import time
from llm_client import call_llm_json, call_llm

BATCH_SIZE = 40  # product names per classification call


def classify_batch(titles: list[str]) -> dict[str, str]:
    """
    Classifies a batch of product titles into short, clean category names.
    Returns {title: category}.
    """
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(titles))
    prompt = f"""Here are {len(titles)} product titles from an e-commerce dataset:

{numbered}

Assign each one a short, general category name (2-3 words max, e.g.
"air cooler", "wardrobe", "bedsheet", "analog watch", "juicer", "dry iron").
Use consistent category names for similar products (e.g. all analog watches
should get the exact same category string).

Return ONLY a JSON object mapping the NUMBER (as a string) to the category,
like: {{"0": "air cooler", "1": "wardrobe", ...}}
"""
    result = call_llm_json(prompt, system="You classify products precisely and consistently.")
    return {titles[int(idx)]: category for idx, category in result.items() if idx.isdigit() and int(idx) < len(titles)}


def summarize_reviews(title: str, sample_reviews: list[str]) -> dict:
    """
    Genuine review summarization grounded in the real review text provided.
    """
    reviews_text = "\n".join(f"- {r[:400]}" for r in sample_reviews)
    prompt = f"""Product: {title}

Here are real customer reviews for this product:
{reviews_text}

Summarize these into:
- "reviews_summary": 2-3 sentences capturing genuine pros AND cons mentioned
  across these reviews. If reviews are overwhelmingly positive with no real
  complaints, say so honestly rather than inventing a con.
- "specs": a short comma-separated string of any product features/specs you
  can infer from the title and reviews combined (do not invent technical
  specs not implied by the text).

Return ONLY JSON with these two fields.
"""
    return call_llm_json(prompt, system="You summarize real customer reviews honestly, without inventing sentiment not present in the text.")


def main():
    if len(sys.argv) < 3:
        print("Usage: python classify_and_summarize.py cleaned_products.json final_products.json [max_products]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    max_products = int(sys.argv[3]) if len(sys.argv) > 3 else 150

    with open(input_path, "r", encoding="utf-8") as f:
        products = json.load(f)

    # Prioritize products with more reviews (more reliable signal), cap total
    products.sort(key=lambda p: p["review_count"], reverse=True)
    products = products[:max_products]
    print(f"Processing top {len(products)} products by review count...")

    # --- Step A: classify all titles into categories, in batches ---
    print("\nClassifying products into categories...")
    titles = [p["title"] for p in products]
    title_to_category = {}

    for i in range(0, len(titles), BATCH_SIZE):
        batch = titles[i:i + BATCH_SIZE]
        try:
            result = classify_batch(batch)
            title_to_category.update(result)
            print(f"  Classified batch {i // BATCH_SIZE + 1} ({len(result)} products)")
        except Exception as e:
            print(f"  Batch {i // BATCH_SIZE + 1} failed: {e}")
        time.sleep(0.5)  # be gentle on rate limits

    # --- Step B: generate genuine review summaries ---
    print("\nSummarizing real reviews per product (this is the slow part)...")
    final_products = []

    for idx, p in enumerate(products):
        category = title_to_category.get(p["title"], "uncategorized")
        try:
            summary_result = summarize_reviews(p["title"], p["sample_reviews"])
        except Exception as e:
            print(f"  Skipping '{p['title'][:50]}' due to error: {e}")
            continue

        final_products.append({
            "id": f"prod_{idx}",
            "category": category,
            "title": p["title"],
            "price": p["price"],
            "specs": summary_result.get("specs", ""),
            "reviews_summary": summary_result.get("reviews_summary", ""),
        })

        if (idx + 1) % 10 == 0:
            print(f"  {idx + 1}/{len(products)} summarized...")
        time.sleep(0.3)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_products, f, indent=2, ensure_ascii=False)

    categories_found = sorted({p["category"] for p in final_products})
    print(f"\nDone. {len(final_products)} products written to {output_path}")
    print(f"Categories found ({len(categories_found)}): {categories_found}")


if __name__ == "__main__":
    main()
