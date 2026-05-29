import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv

load_dotenv("variables.env")
load_dotenv(".env", override=True)

from rag_service import RAGService, RAGApplication, similarity_search_unique

query = "what is lyft business model?"
rag = RAGService()
app = RAGApplication(rag)

name = app.web_search_service.extract_company_name(query)
print("extracted:", repr(name))

v = app.web_search_service.verify_company(name)
print("verify:", v.exists, v.inconclusive, v.verified_name, v.industry_hints)

company = v.verified_name if v.exists or v.inconclusive else None
hints = v.industry_hints or app._industry_hints_from_query(query)
rq = app._build_retrieval_query(query, company_name=company, industry_hints=hints)
print("retrieval:", rq)

results = similarity_search_unique(rag.vector_store, rq, k=5)
for i, (doc, score) in enumerate(results, 1):
    print(f"  {i}. {doc.metadata.get('title')} dist={score:.4f}")

resp, _, _, session = app.search_and_answer(query, top_k=5)
blocked = "Company not verified" in resp and "inconclusive" not in resp.lower()
print("blocked:", blocked)
print(resp[:350])
