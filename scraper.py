"""
scraper.py
Live price/product scraper for Flipkart and Amazon.in

IMPORTANT — READ BEFORE YOU DEMO THIS:
Both sites actively fight scraping. This WILL get blocked sometimes, even with
good headers. That is expected and normal, not a bug you need to fully fix.
This module is designed so that a block never crashes your app — it always
returns a clean "status" so your agent layer can fall back to cached data.

Realistic expectations:
- Flipkart: server-rendered HTML for search pages, moderate difficulty.
  Frequently shows CAPTCHA/bot-check pages to datacenter IPs (common on
  cloud/college wifi, and almost certain if you deploy this on a cloud server).
- Amazon.in: heavier bot detection, more frequent blocks. Treat it as
  "best effort" — you may need a headless browser (Playwright) instead of
  requests+BeautifulSoup to get consistent results, and even that isn't
  guaranteed.

Install:
    pip install requests beautifulsoup4 lxml
"""

import re
import time
import random
from dataclasses import dataclass, field
from typing import Optional

import requests
from bs4 import BeautifulSoup

# Rotate a couple of realistic desktop user-agents. This alone won't defeat
# serious bot detection but it's step one and costs nothing.
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
]

DEFAULT_TIMEOUT = 8  # seconds — fail fast, don't hang your pipeline


@dataclass
class ScrapedListing:
    source: str                 # "flipkart" | "amazon" | "cache"
    title: Optional[str] = None
    price: Optional[float] = None
    currency: str = "INR"
    rating: Optional[float] = None
    rating_count: Optional[int] = None
    url: Optional[str] = None
    status: str = "ok"          # "ok" | "blocked" | "not_found" | "error"
    note: str = ""


def _headers():
    return {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept-Language": "en-IN,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }


def _looks_blocked(html: str) -> bool:
    lowered = html.lower()
    block_signals = [
        "captcha", "unusual traffic", "automated access",
        "verify you are a human", "access denied", "robot check",
    ]
    return any(sig in lowered for sig in block_signals)


def scrape_flipkart(query: str, max_results: int = 5) -> list[ScrapedListing]:
    """
    Scrapes Flipkart search results for a product query.
    Returns a list of ScrapedListing — check `.status` on each before trusting it.
    """
    url = f"https://www.flipkart.com/search?q={requests.utils.quote(query)}"
    try:
        resp = requests.get(url, headers=_headers(), timeout=DEFAULT_TIMEOUT)
    except requests.RequestException as e:
        return [ScrapedListing(source="flipkart", status="error", note=str(e))]

    if resp.status_code != 200:
        return [ScrapedListing(source="flipkart", status="blocked",
                                note=f"HTTP {resp.status_code}")]
    if _looks_blocked(resp.text):
        return [ScrapedListing(source="flipkart", status="blocked",
                                note="bot-detection page returned")]

    soup = BeautifulSoup(resp.text, "lxml")
    results = []

    # NOTE: Flipkart's class names are obfuscated and change periodically.
    # These selectors are a starting point — inspect the live page yourself
    # (View Source / DevTools) before your demo and update if needed.
    cards = soup.select("div._1AtVbE, div._4ddWXP, div._2kHMtA")[:max_results]

    for card in cards:
        title_el = card.select_one("div._4rR01T, a.s1Q9rs, div.KzDlHZ")
        price_el = card.select_one("div._30jeq3")
        rating_el = card.select_one("div._3LWZlK")

        if not title_el or not price_el:
            continue

        price_num = _parse_price(price_el.get_text())
        results.append(ScrapedListing(
            source="flipkart",
            title=title_el.get_text(strip=True),
            price=price_num,
            rating=_parse_float(rating_el.get_text()) if rating_el else None,
            url=url,
            status="ok",
        ))

    if not results:
        return [ScrapedListing(source="flipkart", status="not_found",
                                note="page loaded but no products parsed — "
                                     "selectors likely need updating")]
    return results


def scrape_amazon(query: str, max_results: int = 5) -> list[ScrapedListing]:
    """
    Scrapes Amazon.in search results for a product query.
    Amazon blocks aggressively — expect a higher failure rate than Flipkart.
    """
    url = f"https://www.amazon.in/s?k={requests.utils.quote(query)}"
    try:
        resp = requests.get(url, headers=_headers(), timeout=DEFAULT_TIMEOUT)
    except requests.RequestException as e:
        return [ScrapedListing(source="amazon", status="error", note=str(e))]

    if resp.status_code != 200:
        return [ScrapedListing(source="amazon", status="blocked",
                                note=f"HTTP {resp.status_code}")]
    if _looks_blocked(resp.text):
        return [ScrapedListing(source="amazon", status="blocked",
                                note="bot-detection page returned")]

    soup = BeautifulSoup(resp.text, "lxml")
    results = []

    cards = soup.select("div[data-component-type='s-search-result']")[:max_results]

    for card in cards:
        title_el = card.select_one("h2 span")
        price_el = card.select_one("span.a-price-whole")
        rating_el = card.select_one("span.a-icon-alt")

        if not title_el or not price_el:
            continue

        results.append(ScrapedListing(
            source="amazon",
            title=title_el.get_text(strip=True),
            price=_parse_price(price_el.get_text()),
            rating=_parse_float(rating_el.get_text()) if rating_el else None,
            url=url,
            status="ok",
        ))

    if not results:
        return [ScrapedListing(source="amazon", status="not_found",
                                note="page loaded but no products parsed — "
                                     "selectors likely need updating")]
    return results


def _parse_price(text: str) -> Optional[float]:
    digits = re.sub(r"[^\d.]", "", text)
    try:
        return float(digits) if digits else None
    except ValueError:
        return None


def _parse_float(text: str) -> Optional[float]:
    match = re.search(r"[\d.]+", text)
    return float(match.group()) if match else None


def scrape_all_sources(query: str) -> dict:
    """
    Tries both sources with a small polite delay between them.
    Always returns a result — never raises.
    """
    flipkart_results = scrape_flipkart(query)
    time.sleep(random.uniform(1.0, 2.0))  # be polite, reduce block risk
    amazon_results = scrape_amazon(query)

    return {
        "flipkart": flipkart_results,
        "amazon": amazon_results,
    }


if __name__ == "__main__":
    # Quick manual test — run this file directly to sanity-check on your machine.
    query = "laptop under 50000"
    data = scrape_all_sources(query)
    for source, listings in data.items():
        print(f"\n--- {source.upper()} ---")
        for l in listings:
            print(l)
