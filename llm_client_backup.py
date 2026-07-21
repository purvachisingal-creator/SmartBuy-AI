"""
llm_client.py
Central place every agent calls to talk to Groq. Keeps the API key out of
every individual agent file and gives you one spot to change models later.

Install:
    pip install groq python-dotenv
"""

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # reads .env file in the same folder

_api_key = os.environ.get("GROQ_API_KEY")
if not _api_key:
    raise RuntimeError(
        "GROQ_API_KEY not found. Copy .env.example to .env and paste your "
        "Groq key inside it (get one free at console.groq.com)."
    )

_client = Groq(api_key=_api_key)

# Llama 3.3 70B: strong reasoning, generous free-tier limits, fast on Groq's hardware.
DEFAULT_MODEL = "llama-3.3-70b-versatile"


def call_llm(prompt: str, system: str = "", model: str = DEFAULT_MODEL,
             temperature: float = 0.4, max_tokens: int = 800) -> str:
    """
    Single entry point every agent uses. Returns plain text.
    Raises a clear error on failure instead of silently returning None,
    so a broken agent call surfaces immediately during testing.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = _client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()


def call_llm_json(prompt: str, system: str = "", model: str = DEFAULT_MODEL) -> dict:
    """
    Use when you need structured output (e.g. extracted user profile).
    Instructs the model to return ONLY JSON, then parses it safely.
    """
    import json

    json_instruction = (
        "\n\nRespond with ONLY valid JSON. No markdown formatting, "
        "no backticks, no explanation text before or after."
    )
    raw = call_llm(prompt + json_instruction, system=system, model=model, temperature=0.2)

    # Strip accidental markdown fences if the model adds them anyway
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM did not return valid JSON:\n{raw}") from e


if __name__ == "__main__":
    # Quick sanity test
    print(call_llm("Say hello in exactly 5 words."))
