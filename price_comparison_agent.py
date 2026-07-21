"""
price_comparison_agent.py

Wraps scraper.py with a fallback safety net + LLM reasoning step.

Flow:
  1. Try live scrape (Flipkart + Amazon).
  2. For any source that failed/blocked, fall back to your local dataset
     (cached_prices.json) so the demo never just says "error."
  3. Feed whatever data we DO have to the LLM, which reasons about where
     it's best to buy and clearly states which numbers are live vs cached.

Install:
    pip install requests groq   # or google-generativeai if using Gemini
"""

import json
import os
from pathlib import Path

from scraper import scrape_all_sources, ScrapedListing

CACHE_PATH = Path(__file__).parent / "cached_prices.json"


def load_cache() -> dict:
    """Loads your pre-scraped / dataset-derived fallback prices.
    Expected format:
    {
      "laptop under 50000": {
        "flipkart": {"title": "...", "price": 49999, "rating": 4.3},
        "amazon":   {"title": "...", "price": 51490, "rating": 4.1}
      },
      ...
    }
    Populate this from your Kaggle/HuggingFace dataset ahead of time so
    there's always something to fall back on for your demo categories.
    """
    if not CACHE_PATH.exists():
        return {}
    with open(CACHE_PATH, "r") as f:
        return json.load(f)


def get_best_available_listing(query: str, live_results: list[ScrapedListing],
                                cache: dict, source: str) -> dict:
    """
    Picks the best usable result for one source: prefer live data if it
    actually succeeded, otherwise fall back to cache, otherwise mark missing.
    """
    ok_results = [r for r in live_results if r.status == "ok" and r.price]
    if ok_results:
        best = min(ok_results, key=lambda r: r.price)
        return {
            "source": source,
            "title": best.title,
            "price": best.price,
            "rating": best.rating,
            "data_origin": "live",
        }

    cached = cache.get(query, {}).get(source)
    if cached:
        return {
            "source": source,
            "title": cached.get("title"),
            "price": cached.get("price"),
            "rating": cached.get("rating"),
            "data_origin": "cached (live scrape unavailable)",
        }

    return {
        "source": source,
        "title": None,
        "price": None,
        "rating": None,
        "data_origin": "unavailable",
    }


def compare_prices(query: str) -> dict:
    """
    Main entry point. Returns a structured comparison dict ready to hand
    to the LLM for the final "where should I buy this" explanation.
    """
    cache = load_cache()
    live = scrape_all_sources(query)

    flipkart = get_best_available_listing(query, live["flipkart"], cache, "flipkart")
    amazon = get_best_available_listing(query, live["amazon"], cache, "amazon")

    return {"query": query, "listings": [flipkart, amazon]}


def build_llm_prompt(comparison: dict) -> str:
    """
    Builds the prompt for your Decision/Price Comparison agent's LLM call.
    Plug this into your Groq/Gemini call in the main pipeline.
    """
    listings_text = "\n".join(
        f"- {l['source'].capitalize()}: "
        f"{l['title'] or 'No data available'} — "
        f"{'₹' + str(l['price']) if l['price'] else 'price unavailable'} "
        f"(rating: {l['rating'] or 'n/a'}) "
        f"[{l['data_origin']}]"
        for l in comparison["listings"]
    )

    return f"""You are a shopping price-comparison assistant.

Product searched: "{comparison['query']}"

Data collected:
{listings_text}

Task:
1. State clearly which source currently has the lower price, IF price data
   is available for more than one source.
2. If a source's data is marked "cached", mention that this price may not
   reflect the current live price, and recommend the user double check
   before purchasing.
3. If a source is "unavailable", say so plainly instead of guessing.
4. Give a short, honest recommendation on where it's better to buy,
   considering price and rating together.
5. Do not invent numbers that were not provided above.

Respond in 3-4 sentences, plain language, no markdown headers.
"""


if __name__ == "__main__":
    result = compare_prices("laptop under 50000")
    print(json.dumps(result, indent=2))
    print("\n--- LLM PROMPT ---\n")
    print(build_llm_prompt(result))
