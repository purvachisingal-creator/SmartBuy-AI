"""
main.py

Ties all 5 agents into one interactive flow:
  Category input -> category guard -> Requirement Agent (dynamic questions)
  -> Retrieval Agent (RAG) -> Analysis Agent -> Timing/Budget Agent
  -> Decision Agent -> final report printed as a Purchase Evidence Panel.

Run:
    python main.py
"""

from requirement_agent import generate_questions, extract_profile
from retrieval_agent import retrieve, get_supported_categories, build_index
from analysis_agent import analyze_products
from timing_budget_agent import analyze_timing_and_budget
from decision_agent import make_decision
import json


def print_header(text: str):
    print("\n" + "=" * 60)
    print(text)
    print("=" * 60)


def category_guard(user_category: str, supported: set[str]) -> bool:
    """
    Checks the user's typed category against what's actually in the dataset.
    Returns True if supported, False otherwise (and prints an honest message).
    """
    if user_category.lower().strip() in supported:
        return True

    print(f"\nI don't currently have grounded product data for '{user_category}'.")
    print(f"Right now I can give a real, evidence-backed recommendation for: "
          f"{', '.join(sorted(supported))}.")
    print("You're welcome to try one of those, or I can still generate "
          "clarifying questions for your category, but any recommendation "
          "would not be backed by real retrieved product/price/review data.")
    return False

 # add this at the top with your other imports

def run_pipeline():
    print_header("SmartBuy AI — Shopping Decision Assistant")

    supported = get_supported_categories()
    category = input(f"\nWhat product are you looking to buy? "
                      f"(supported right now: {', '.join(sorted(supported))})\n> ").strip()

    is_supported = category_guard(category, supported)
    if not is_supported:
        proceed = input("\nContinue anyway with unverified general advice? (y/n): ").strip().lower()
        if proceed != "y":
            print("Okay — come back anytime with a supported category.")
            return

    # --- Requirement Agent ---
    print_header("Understanding your needs")
    questions = generate_questions(category)
    qa_pairs = []
    for q in questions:
        answer = input(f"{q}\n> ").strip()
        qa_pairs.append((q, answer))

    profile = extract_profile(category, qa_pairs)
    profile["category"] = category.lower().strip()
    print("\nYour profile:", profile)

    # DUMP 1
    with open("sample_output_profile.json", "w") as f:
        json.dump(profile, f, indent=2)

    if not is_supported:
        print("\n(No grounded data available for this category — stopping here.)")
        return

    # --- Retrieval Agent ---
    print_header("Searching for matching products")
    retrieved = retrieve(profile)
    if not retrieved:
        print("No matching products found in the dataset for this profile.")
        return
    for r in retrieved:
        print(f" - {r['title']} (₹{r['price']})")

    # DUMP 2
    with open("sample_output_retrieved.json", "w") as f:
        json.dump(retrieved, f, indent=2)

    # --- Analysis Agent ---
    print_header("Analyzing fit against your needs")
    analyzed = analyze_products(profile, retrieved)

    # DUMP 3
    with open("sample_output_analyzed.json", "w") as f:
        json.dump(analyzed, f, indent=2)

    # --- Timing/Budget Agent ---
    print_header("Checking timing and budget")
    final_products = analyze_timing_and_budget(profile, analyzed)

    # DUMP 4
    with open("sample_output_final_products.json", "w") as f:
        json.dump(final_products, f, indent=2)

    # --- Decision Agent ---
    print_header("Final Recommendation")
    decision = make_decision(profile, final_products)

    # DUMP 5
    with open("sample_output_decision.json", "w") as f:
        json.dump(decision, f, indent=2)

    print(f"\nRecommended: {decision.get('recommended_product')}")
    print(f"Confidence: {decision.get('confidence_score')}/100")
    print(f"\nWhy: {decision.get('explanation')}")
    print(f"\nAlternative option: {decision.get('alternative_product')}")
    print(f"\nDevil's advocate check: {decision.get('devils_advocate')}")

    print_header("Purchase Evidence Panel")
    panel = decision.get("evidence_panel", {})
    print(f"Need Match:    {panel.get('need_match')}")
    print(f"Budget Match:  {panel.get('budget_match')}")
    print(f"Timing:        {panel.get('timing')}")
    print(f"Top Strength:  {panel.get('top_pro')}")


if __name__ == "__main__":
    build_index()
    run_pipeline()


