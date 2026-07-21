"""
llm_client.py
Central place every agent calls to talk to Groq. Keeps the API key out of
every individual agent file and gives you one spot to change models later.

Install:
    pip install groq python-dotenv
"""

import os
import json
import hashlib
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

# --- Simple local cache so repeated test runs don't burn API tokens ---
_CACHE_FILE = "llm_cache.json"


def _load_cache() -> dict:
    if os.path.exists(_CACHE_FILE):
        try:
            with open(_CACHE_FILE, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_cache(cache: dict):
    with open(_CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)


def _cache_key(prompt: str, system: str, model: str, temperature: float) -> str:
    raw = f"{model}|{temperature}|{system}|{prompt}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def call_llm(prompt: str, system: str = "", model: str = DEFAULT_MODEL,
             temperature: float = 0.4, max_tokens: int = 800,
             use_cache: bool = True) -> str:
    """
    Single entry point every agent uses. Returns plain text.
    Raises a clear error on failure instead of silently returning None,
    so a broken agent call surfaces immediately during testing.

    use_cache=True (default): identical calls (same prompt/system/model/temp)
    are served from a local file instead of hitting the API again. Set
    use_cache=False to force a fresh call.
    """
    cache = _load_cache() if use_cache else {}
    key = _cache_key(prompt, system, model, temperature)

    if use_cache and key in cache:
        return cache[key]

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
    result = response.choices[0].message.content.strip()

    if use_cache:
        cache[key] = result
        _save_cache(cache)

    return result


def call_llm_json(prompt: str, system: str = "", model: str = DEFAULT_MODEL,
                   use_cache: bool = True) -> dict:
    """
    Use when you need structured output (e.g. extracted user profile).
    Instructs the model to return ONLY JSON, then parses it safely.
    """
    json_instruction = (
        "\n\nRespond with ONLY valid JSON. No markdown formatting, "
        "no backticks, no explanation text before or after."
    )
    raw = call_llm(prompt + json_instruction, system=system, model=model,
                    temperature=0.2, use_cache=use_cache)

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
    # Quick sanity test (also cached — running this file twice in a row costs
    # tokens only once)
    print(call_llm("Say hello in exactly 5 words."))