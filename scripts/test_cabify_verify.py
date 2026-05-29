import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv

load_dotenv("variables.env")
load_dotenv(".env", override=True)

from web_search_service import WebSearchService

ws = WebSearchService()
for q in [
    "Cabify",
    "Cabify company",
    "Cabify VTC",
    "site:wikipedia.org Cabify",
]:
    r = list(ws.ddgs.text(q, max_results=3))
    print(f"{q!r} -> {len(r)} results")
    if r:
        print(f"  title: {r[0].get('title', '')[:90]}")
        print(f"  body: {r[0].get('body', '')[:120]}")

print("\n--- verify_company ---")
result = ws.verify_company("cabify")
print("exists:", result.exists, "verified:", result.verified_name, "conf:", result.confidence)
