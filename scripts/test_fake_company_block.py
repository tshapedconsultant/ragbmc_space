"""Quick check: unknown fake company must be blocked before RAG."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv("variables.env")
load_dotenv(".env", override=True)

from rag_service import RAGService, RAGApplication

rag = RAGService()
app = RAGApplication(rag)
query = "What is Xyzfakecorp's business model?"
resp, _, _, _ = app.search_and_answer(query, top_k=5)
blocked = "Company not verified" in resp
print("BLOCKED:", blocked)
print(resp[:400])
