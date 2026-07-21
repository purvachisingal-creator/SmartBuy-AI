"""
timing_budget_agent.py

Agent 4 of 5: Timing / Budget Agent.

Two responsibilities combined (matches your original 11-agent design,
collapsed into one for a buildable 15-day pipeline):
  1. Buy now vs wait — reasons over price history to advise timing.
  2. Budget optimization — flags if a product exceeds budget and whether
     a cheaper alternative in the retrieved set offers better value.

Price history here is SIMULATED, not live-scraped — see note below.
This is an honest, documented limitation (see README_setup.md pattern
used elsewhere in this project): real historical price tracking needs a
paid service (e.g. Keepa) which isn't available without cost. Simulating
it lets you demonstrate the reasoning logic; swap in real data later if
you get access to a price-history source.
"""

import random
from llm_client import call_llm_json


def simulate_price_history(current_price: float, days: int = 90) -> list[dict]:
    """
    Generates a plausible-looking price history ending at current_price.
    Clearly a placeholder — replace with real historical data if you ever
    get access to a price-tracking API or your own scraped time series.
    """
    history = []
    price = current_price * random.uniform(1.05, 1.20)  # started a bit higher
    for day in range(days, 0, -10):
        fluctuation = random.uniform(-0.06, 0.04)
        price = max(current_price * 0.85, price * (1 + fluctuation))
        history.append({"days_ago": day, "price": round(price, 2)})
    history.append({"days_ago": 0, "price": current_price})
    return history


def analyze_timing_and_budget(profile: dict, analyzed_products: list[dict]) -> list[dict]:
    """
    For each analyzed product, adds:
      - simulated price history
      - a buy-now-or-wait recommendation
      - a budget note (within budget / over budget / better value alternative exists)
    """
    budget_max = profile.get("budget_max")
    results = []

    for product in analyzed_products:
        history = simulate_price_history(product["price"])
        lowest = min(h["price"] for h in history)
        highest = max(h["price"] for h in history)

        prompt = f"""Product: {product['title']}
Current price: ₹{product['price']}
Price over the last 90 days (simulated data, days_ago:price): {history}
Historical lowest: ₹{lowest}
Historical highest: ₹{highest}
User's stated budget max: ₹{budget_max if budget_max else 'not specified'}

Task: Give a short buy-now-or-wait recommendation.
Return JSON with:
- "timing_recommendation": one of "buy now", "wait for a better price", "price is currently fair"
- "timing_reason": one short sentence grounded in the price history numbers given
- "within_budget": true/false based on comparing current price to budget max
  (true if no budget was specified)
- "budget_note": one short sentence, e.g. noting if it's over budget by how much,
  or confirming it fits comfortably
"""
        result = call_llm_json(
            prompt,
            system="You reason strictly from the numeric price data given. "
                   "Never invent price points not present in the data."
        )

        results.append({
            **product,
            "price_history": history,
            "timing": result,
        })

    return results


if __name__ == "__main__":
    from retrieval_agent import retrieve
    from analysis_agent import analyze_products

    test_profile = {
        "category": "sunscreen",
        "budget_max": 500,
        "primary_use_case": "daily outdoor use, sports",
        "key_preferences": ["non-oily", "acne-prone"],
    }

    retrieved = retrieve(test_profile)
    analyzed = analyze_products(test_profile, retrieved)
    final = analyze_timing_and_budget(test_profile, analyzed)

    for r in final:
        print(f"\n=== {r['title']} (₹{r['price']}) ===")
        t = r["timing"]
        print("Timing:", t.get("timing_recommendation"), "—", t.get("timing_reason"))
        print("Budget:", t.get("within_budget"), "—", t.get("budget_note"))
