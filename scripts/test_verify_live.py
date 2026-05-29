import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
load_dotenv("variables.env")
load_dotenv(".env", override=True)

from web_search_service import WebSearchService

ws = WebSearchService()
q = "What is Xyzfakecorp's business model?"
name = ws.extract_company_name(q)
print("extracted:", repr(name))
if name:
    r = ws.verify_company(name)
    print("exists:", r.exists, "conf:", round(r.confidence, 3))
    print("verified:", r.verified_name, "suggestions:", r.suggestions)
    print("hint:", r.source_hint[:80] if r.source_hint else "")
