"""
analysis_agent.py

Agent 3 of 5: Analysis Agent.

Takes the user profile (from Requirement Agent) + retrieved products
(from Retrieval Agent) and, for each product, produces:
  - a short pros/cons summary
  - whether it actually satisfies the user's stated need (Need Analysis)
  - a compatibility score out of 100 with a one-line reason

This is the "does it really fit MY need" layer — not just a review summary,
but a judgment call grounded in the retrieved data.
"""

from llm_client import call_llm_json


def analyze_products(profile: dict, retrieved_products: list[dict]) -> list[dict]:
    """
    Runs one LLM call per product (not batched) so each analysis is focused
    and the prompt stays small — keeps latency and error surface manageable
    for a 15-day build. Returns the same products enriched with analysis.
    """
    analyzed = []

    for product in retrieved_products:
        prompt = f"""User profile:
- Category: {profile.get('category')}
- Use case: {profile.get('primary_use_case')}
- Budget max: {profile.get('budget_max', 'not specified')}
- Preferences: {', '.join(profile.get('key_preferences', []))}

Product being evaluated:
- Title: {product['title']}
- Price: ₹{product['price']}
- Specs: {product['specs']}
- Review summary: {product['reviews_summary']}

Analyze this product against the user's profile. Return JSON with these fields:
- "pros": a list of 2-4 short strings, grounded ONLY in the specs/reviews given
- "cons": a list of 1-3 short strings, grounded ONLY in the specs/reviews given
- "need_match": a 1-2 sentence honest judgment on whether this product
  actually satisfies the user's stated use case and preferences, including
  any real limitation (e.g. "may not be sufficient for X because Y")
- "compatibility_score": integer 0-100 reflecting fit to THIS user's profile
  specifically (not a generic quality score)
- "score_reason": one short sentence explaining the compatibility_score

Do not invent specs, prices, or review content not given above.
"""
        result = call_llm_json(
            prompt,
            system="You are an honest, evidence-based product analyst. "
                   "You do not oversell products and you clearly state limitations."
        )
        analyzed.append({**product, "analysis": result})

    return analyzed


if __name__ == "__main__":
    # Manual test using the same profile/retrieval shape as retrieval_agent.py
    from retrieval_agent import retrieve

    test_profile = {
        "category": "sunscreen",
        "budget_max": 500,
        "primary_use_case": "daily outdoor use, sports",
        "key_preferences": ["non-oily", "acne-prone"],
    }

    retrieved = retrieve(test_profile)
    results = analyze_products(test_profile, retrieved)

    for r in results:
        print(f"\n=== {r['title']} (₹{r['price']}) ===")
        a = r["analysis"]
        print("Pros:", a.get("pros"))
        print("Cons:", a.get("cons"))
        print("Need match:", a.get("need_match"))
        print(f"Compatibility: {a.get('compatibility_score')}/100 — {a.get('score_reason')}")
