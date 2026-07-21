"""
requirement_agent.py

Agent 1 of 5: Requirement Agent.

Two jobs:
  1. generate_questions(category) — dynamically creates clarifying questions
     for ANY category, even ones never seen before. This is what makes the
     system "unlimited category" capable without hardcoding a question bank.
  2. extract_profile(category, qa_pairs) — turns the user's answers into a
     clean structured JSON profile that later agents (Retrieval, Analysis,
     Decision) can all consume consistently.
"""

from llm_client import call_llm, call_llm_json


def generate_questions(category: str, num_questions: int = 5) -> list[str]:
    """
    Generates smart clarifying questions for whatever category the user
    typed — no hardcoded question bank needed.
    """
    prompt = f"""A user wants to buy a product in this category: "{category}"

Generate exactly {num_questions} clarifying questions a helpful shopping
consultant would ask before recommending a specific product. Focus on:
- primary use case / goal
- budget
- the 1-2 most important differentiating features for THIS category
- any deal-breaker preferences (e.g. size, sensitivity, compatibility)

Return ONLY a JSON list of strings, nothing else. Example format:
["question 1", "question 2", "question 3"]
"""
    result = call_llm_json(prompt, system="You are a precise, concise shopping consultant.")

    # call_llm_json returns a dict normally; handle both dict-wrapped and raw list cases
    if isinstance(result, dict):
        # some models wrap it like {"questions": [...]}
        for value in result.values():
            if isinstance(value, list):
                return value
        raise ValueError(f"Unexpected question format: {result}")
    if isinstance(result, list):
        return result
    raise ValueError(f"Unexpected question format: {result}")


def extract_profile(category: str, qa_pairs: list[tuple[str, str]]) -> dict:
    """
    Takes the question/answer pairs collected from the user and turns them
    into a structured profile dict. This profile is what gets passed to
    every downstream agent.
    """
    qa_text = "\n".join(f"Q: {q}\nA: {a}" for q, a in qa_pairs)

    prompt = f"""Category: {category}

Here are the user's answers to clarifying questions:
{qa_text}

Extract a structured user profile as JSON with these fields:
- "category": the product category
- "budget_min": numeric lower bound if mentioned, else null
- "budget_max": numeric upper bound if mentioned, else null
- "primary_use_case": short string describing what they'll use it for
- "key_preferences": a list of short strings capturing important preferences
  or deal-breakers mentioned
- "notes": any other relevant detail as a short string, or empty string

Only use information the user actually provided. Do not invent details.
"""
    return call_llm_json(prompt, system="You extract structured data precisely and only from given input.")


if __name__ == "__main__":
    # Quick manual test
    category = "sunscreen"
    questions = generate_questions(category)
    print("Generated questions:")
    for q in questions:
        print(" -", q)

    # Simulate user answers for testing
    sample_answers = [
        (questions[0], "Daily outdoor use, I play sports"),
        (questions[1], "Under 500 rupees"),
        (questions[2] if len(questions) > 2 else "Skin type?", "Oily, acne-prone"),
    ]
    profile = extract_profile(category, sample_answers)
    print("\nExtracted profile:")
    print(profile)
