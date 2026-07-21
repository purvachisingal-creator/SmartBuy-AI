"""
retrieval_agent.py

Agent 2 of 5: Retrieval Agent (the RAG core).

Two jobs:
  1. build_index() — one-time ingestion of your product dataset into ChromaDB.
     Run this once whenever your dataset changes.
  2. retrieve(profile) — given a structured user profile from the Requirement
     Agent, embeds the profile as a query and pulls back the most relevant
     products + their review summaries.

This module is fully category-agnostic: it doesn't know or care what
"sunscreen" or "laptop" means. Whatever categories exist in your dataset
are automatically searchable.

Install:
    pip install chromadb
"""

import json
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

DATA_PATH = Path(__file__).parent / "sample_products.json"
DB_PATH = Path(__file__).parent / "chroma_db"

# Free, local embedding model — no API calls, no cost, runs on CPU fine for this scale.
_embedding_fn = embedding_functions.DefaultEmbeddingFunction()

_client = chromadb.PersistentClient(path=str(DB_PATH))
_collection = _client.get_or_create_collection(
    name="products",
    embedding_function=_embedding_fn,
)


def get_supported_categories() -> set[str]:
    """
    Returns every distinct category currently in the dataset. Used by the
    category guard so the system knows what it can honestly answer for.
    """
    with open(DATA_PATH, "r") as f:
        products = json.load(f)
    return {p["category"].lower() for p in products}


def build_index():
    """
    Loads sample_products.json and (re)builds the ChromaDB collection.
    Safe to re-run — it clears and rebuilds rather than duplicating entries.
    """
    with open(DATA_PATH, "r") as f:
        products = json.load(f)

    # Clear existing entries so re-running this doesn't create duplicates
    existing_ids = _collection.get()["ids"]
    if existing_ids:
        _collection.delete(ids=existing_ids)

    documents = []
    metadatas = []
    ids = []

    for p in products:
        # Combine the fields that matter for semantic search into one text blob
        doc_text = (
            f"{p['title']}. Category: {p['category']}. "
            f"Specs: {p['specs']}. Reviews: {p['reviews_summary']}"
        )
        documents.append(doc_text)
        metadatas.append({
            "title": p["title"],
            "category": p["category"],
            "price": p["price"],
            "specs": p["specs"],
            "reviews_summary": p["reviews_summary"],
        })
        ids.append(p["id"])

    _collection.add(documents=documents, metadatas=metadatas, ids=ids)
    print(f"Indexed {len(products)} products into ChromaDB.")


def retrieve(profile: dict, top_k: int = 3) -> list[dict]:
    """
    Takes the structured profile from the Requirement Agent and retrieves
    the most relevant products, filtered to the profile's category so a
    sunscreen search never accidentally returns laptops.
    """
    category = profile.get("category", "").lower()

    query_text = (
        f"Category: {category}. "
        f"Use case: {profile.get('primary_use_case', '')}. "
        f"Preferences: {', '.join(profile.get('key_preferences', []))}. "
        f"Budget max: {profile.get('budget_max', 'not specified')}."
    )

    results = _collection.query(
        query_texts=[query_text],
        n_results=top_k,
        where={"category": category} if category else None,
    )

    retrieved = []
    if results["metadatas"] and results["metadatas"][0]:
        for meta, distance in zip(results["metadatas"][0], results["distances"][0]):
            retrieved.append({**meta, "relevance_distance": distance})

    return retrieved


if __name__ == "__main__":
    build_index()

    print("\nSupported categories:", get_supported_categories())

    # Simulated profile like what requirement_agent.py would produce
    test_profile = {
        "category": "sunscreen",
        "budget_max": 500,
        "primary_use_case": "daily outdoor use, sports",
        "key_preferences": ["non-oily", "acne-prone"],
    }

    print("\nRetrieved products for sunscreen profile:")
    for r in retrieve(test_profile):
        print(f"\n- {r['title']} (₹{r['price']}, distance={r['relevance_distance']:.3f})")
        print(f"  Reviews: {r['reviews_summary']}")
