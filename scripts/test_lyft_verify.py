import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv

load_dotenv("variables.env")
load_dotenv(".env", override=True)

from web_search_service import WebSearchService

ws = WebSearchService()
for name in ["lyft", "Lyft"]:
    r = ws.verify_company(name)
    print(f"{name!r}: exists={r.exists} inconclusive={r.inconclusive} verified={r.verified_name!r} hints={r.industry_hints!r}")
