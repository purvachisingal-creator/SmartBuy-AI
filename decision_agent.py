"""
decision_agent.py

Agent 5 of 5: Decision Agent.

Takes everything the previous 4 agents produced and synthesizes a final
recommendation:
  - Ranks products, picks a top recommendation
  - Full explanation citing need-match, budget, and timing together
  - Confidence score
  - Devil's Advocate check: does the user even need this purchase right now?
"""

from llm_client import call_llm_json


def make_decision(profile: dict, final_products: list[dict]) -> dict:
    """
    final_products: output of timing_budget_agent.analyze_timing_and_budget()
    Each item already has .analysis (pros/cons/need_match/compatibility_score)
    and .timing (timing_recommendation/budget_note).
    """
    # Build a compact summary of each product for the prompt so it stays
    # small even if you retrieve more than 3 products later.
    product_summaries = []
    for p in final_products:
        a = p["analysis"]
        t = p["timing"]
        product_summaries.append({
            "title": p["title"],
            "price": p["price"],
            "compatibility_score": a.get("compatibility_score"),
            "need_match": a.get("need_match"),
            "pros": a.get("pros"),
            "cons": a.get("cons"),
            "timing_recommendation": t.get("timing_recommendation"),
            "within_budget": t.get("within_budget"),
        })

    prompt = f"""User profile:
- Category: {profile.get('category')}
- Use case: {profile.get('primary_use_case')}
- Budget max: {profile.get('budget_max', 'not specified')}
- Preferences: {', '.join(profile.get('key_preferences', []))}

Candidate products with prior analysis:
{product_summaries}

Task: Make a final purchase recommendation. Return JSON with:
- "recommended_product": the title of the single best product, or null if
  none of them are a good fit
- "explanation": 2-4 sentences explaining the choice, referencing need-match,
  budget fit, and timing together — grounded ONLY in the data given above
- "confidence_score": integer 0-100 for how confident this recommendation is
- "alternative_product": title of the second-best option, or null
- "devils_advocate": a short, honest note on whether the user should
  reconsider buying at all right now (e.g. if all options are mediocre,
  if waiting would clearly help, or state there's no reason to hold off
  if the top pick is genuinely solid) — do not manufacture doubt if the
  data doesn't support it
- "evidence_panel": an object with these boolean/string fields for the top
  recommended product: "need_match" (true/false), "budget_match" (true/false),
  "timing" (copy the timing_recommendation string), "top_pro" (single
  strongest pro as a short string)
"""

    return call_llm_json(
        prompt,
        system="You are a final-decision shopping advisor. You are honest "
               "about tradeoffs, never oversell, and only reason from the "
               "data explicitly provided."
    )


if __name__ == "__main__":
    from retrieval_agent import retrieve
    from analysis_agent import analyze_products
    from timing_budget_agent import analyze_timing_and_budget

    test_profile = {
        "category": "sunscreen",
        "budget_max": 500,
        "primary_use_case": "daily outdoor use, sports",
        "key_preferences": ["non-oily", "acne-prone"],
    }

    retrieved = retrieve(test_profile)
    analyzed = analyze_products(test_profile, retrieved)
    final_products = analyze_timing_and_budget(test_profile, analyzed)

    decision = make_decision(test_profile, final_products)

    print("\n=== FINAL RECOMMENDATION ===")
    print("Recommended:", decision.get("recommended_product"))
    print("Explanation:", decision.get("explanation"))
    print("Confidence:", decision.get("confidence_score"))
    print("Alternative:", decision.get("alternative_product"))
    print("Devil's advocate:", decision.get("devils_advocate"))
    print("Evidence panel:", decision.get("evidence_panel"))
