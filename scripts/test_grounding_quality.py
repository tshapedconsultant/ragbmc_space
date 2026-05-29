"""Compare grounding quality for an in-DB company before/after block-aware scoring."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv

load_dotenv("variables.env")
load_dotenv(".env", override=True)

from rag_service import RAGService, RAGApplication

rag = RAGService()
app = RAGApplication(rag)

for query in ["What is Uber's business model?", "What is Netflix's business model?"]:
    resp, _, _, session = app.search_and_answer(query, top_k=5)
    v = session.get("validation") or {}
    score = v.get("overall_grounding_score", 0.0)
    halluc = v.get("hallucination_count", 0)
    total = v.get("total_items", 0)
    grounded = 0
    strong = 0
    from bmc_validator import GROUNDED_THRESHOLD
    for b in v.get("blocks", {}).values():
        for _item, conf in b.get("grounded_items", []):
            grounded += 1
            if conf >= GROUNDED_THRESHOLD:
                strong += 1
    print(f"=== {query}")
    print(f"  score={score:.0%} grounded={grounded}/{total} strong(checkmark)={strong} halluc={halluc}")
