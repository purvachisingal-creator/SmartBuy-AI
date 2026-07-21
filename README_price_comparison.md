# Price Comparison Agent — Setup & Honest Notes

## What this does
- Attempts to live-scrape Flipkart + Amazon.in for a product query.
- If either site blocks the request (very likely at some point — this is
  normal, not a sign something's wrong with your code), it silently falls
  back to `cached_prices.json` instead of crashing or returning nothing.
- Feeds whatever real data is available into an LLM prompt that explains
  where it's best to buy — and is instructed to say clearly when it's using
  cached vs. live numbers, instead of pretending everything is live.

## Setup
```bash
pip install requests beautifulsoup4 lxml
```

Test the raw scraper on your own machine (not in a sandboxed/cloud
environment — datacenter IPs get blocked far more often than home wifi):
```bash
python scraper.py
```

Test the full agent pipeline:
```bash
python price_comparison_agent.py
```

## Before your demo — do this, don't skip it
1. **Run `scraper.py` a day or two before presenting**, on the actual network
   you'll demo from. If Flipkart/Amazon block it, you'll know in advance and
   can rely on the cache path instead of finding out live in front of your evaluator.
2. **Expand `cached_prices.json`** to cover every query you plan to demo,
   pulled from your dataset. This is your safety net — treat it as required,
   not optional.
3. **Inspect current page structure** if scraping returns `not_found` —
   Flipkart/Amazon change their HTML class names periodically. Open the
   search page in your browser, use "Inspect Element" on a product card,
   and update the CSS selectors in `scraper.py` (`soup.select(...)` lines)
   to match what you see.

## Known limitations (say these in your report — they're genuine, not excuses)
- Bot detection means live scraping is inherently unreliable; this is a
  known constraint of not using paid APIs, not a coding gap.
- Selectors will go stale over time and need occasional manual updates.
- No rotating proxies are used, so repeated rapid requests from one IP
  will get flagged faster than occasional ones. Add `time.sleep()` between
  calls if testing repeatedly (already done between the two sites, but add
  more if testing one site many times in a row).
- Amazon in particular may return blocked/CAPTCHA pages more often than
  Flipkart — do not be surprised if Amazon needs to fall back to cache
  most of the time, while Flipkart works live more often.

## Wiring into your main pipeline
Call `compare_prices(query)` from your Price Comparison Agent step, then
pass `build_llm_prompt(result)` into your existing Groq/Gemini API call
(same pattern as your other agents). The output naturally slots into your
Purchase Evidence Panel since it already labels live vs. cached data.
